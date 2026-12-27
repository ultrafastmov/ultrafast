//! What a canvas shows at a frame: where each of its layers is during the
//! shutter ([`Look`]), then all that as numbers for the GPU ([`Look::scene`]).
//! None of it needs the GPU.

use super::cuts::{self, Cut};
use super::paint::{self, Data, Item, Lit, Part, Scene, What};
use super::*;
use crate::carry::{self, Carry, Goes, Going, Motion, at_each, same};
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::rc::Rc;
use std::sync::atomic::AtomicU64;
use ultrafast_geom::GeomError;

mod plates;

/// A number no [`Look`] had yet.
fn next_mark() -> u64 {
    static LAST: AtomicU64 = AtomicU64::new(0);
    LAST.fetch_add(1, Relaxed) + 1
}

/// How far (texels) something goes during the shutter to be blurred: less
/// changes nothing anyone can see.
pub(super) const SEEN: f64 = 0.5;
/// How much of a shape's thickness both edges of its light may cover before
/// its shade narrows ([`light`]).
use light::{LIT_WIDTH, SHADE_WIDTH, THIN};

/// A blur that spreads less (texels) is not seen: an edge is a texel wide.
const SHARP: f64 = 0.15;
/// How far, for how far it is spread, a blurred shape may go during the
/// shutter and be drawn as it is at the frame's time: its average is less
/// than half a step of 8 bits off that. And how far off the middle of its way
/// it may be there.
const CALM: f64 = 0.4;
const STEADY: f64 = 0.015;
/// How far (texels) something may be, at the frame's time, from halfway between
/// where it starts and ends within the shutter for where it is at a sample to
/// be found from these three: a curve through them, which for what goes on
/// smoothly is that to a few hundredths of this. (And no farther off than twice
/// this, were it to jump.) All else is worked out at each sample.
const BENDS: f64 = 0.125;
/// How many texels of a picture on a quad one of the frame's may be for it to be
/// read whole.
const SKIPS: f64 = 1.25;
/// Texels of a soft shape's picture: one of more is drawn as far as the frame
/// shows it, and never with more than the second.
const SOFT_WHOLE: f64 = (4 << 20) as f64;
const SOFT_MOST: f64 = (32 << 20) as f64;
/// And across or down.
const SOFT_WIDE: f64 = 16000.0;
/// Such a part goes on this far (texels) at once.
const SOFT_STEP: f64 = 256.0;

/// No light.
const UNLIT: u32 = u32::MAX;

/// Whether what goes from `a` over `m` (at the frame's own time) to `b` during
/// the shutter jumps, or goes far: a blurred layer then has its own of each
/// sample. All else looks the same with the frame's. (An edge that crosses a
/// texel while its color goes from `a` to `b` is an eighth of the way off.)
fn jumps(a: f32, m: f32, b: f32) -> bool {
    (a + b - 2.0 * m).abs() > 1.0 / 64.0 || (a - b).abs() > 1.0 / 32.0
}

/// Whether what does so comes or goes at an instant of the shutter, or nearly:
/// then it is laid over the rest at every sample, though it holds still. (Of
/// what fades slowly where it is, as much as shows on average looks the same.)
fn leaps([a, m, b]: [f32; 3]) -> bool {
    turns_at([a, m, b]) || (a - b).abs() > 0.25
}

/// Whether what goes from `a` over `m` to `b` goes there by a leap.
fn turns_at([a, m, b]: [f32; 3]) -> bool {
    (a + b - 2.0 * m).abs() > 1.0 / 16.0
}

/// Whether what drives a param takes it, between its own times `t`, well past
/// all it is at these: an expression may turn many times while the shutter is
/// open. (All else is taken to go from one to the next.)
pub fn strays(p: &Param, t: Three) -> bool {
    if !p.is_animated() || matches!(p, Param::Animated { .. }) || same(&t) {
        return false;
    }
    let at = |t: f64| {
        let mut v = [0.0; 4];
        p.eval_to(t, &mut v).map_or([0.0; 4], |_| v)
    };
    let known = t.map(at);
    let past = |v: [f64; 4]| {
        (0..4).any(|k| {
            let of = known.map(|v| v[k]);
            v[k] < of.into_iter().fold(f64::INFINITY, f64::min) - 1.0 / 32.0
                || v[k] > of.into_iter().fold(f64::NEG_INFINITY, f64::max) + 1.0 / 32.0
        })
    };
    [1, 2, 3, 5, 6, 7]
        .into_iter()
        .any(|k| past(at(t[0] + (t[2] - t[0]) * f64::from(k) / 8.0)))
}

/// A transform over a canvas.
#[derive(Debug)]
pub(super) struct Over {
    /// The clocks it is on.
    chain: Vec<Timing>,
    what: Move,
    changes: Changes,
}

impl Over {
    pub fn of(n: &Node, chain: &[Timing], fmt: &ultrafast_graph::Format) -> Over {
        Over {
            chain: chain.to_vec(),
            what: Move::of(n, fmt),
            changes: n.changes(),
        }
    }

    /// Whether these are its clocks.
    pub fn is_on(&self, chain: &[Timing]) -> bool {
        self.chain == chain
    }
}

/// How a layer is put on the frame: a transform and all those it is under.
#[derive(Debug, Clone, Copy)]
struct Way {
    parent: u32,
    /// Of [`Canvas::moves`], those over the canvas after them; [`NONE`]: the
    /// frame's texels.
    what: u32,
    /// Of [`Canvas::clocks`], those over the canvas after them.
    clock: u32,
    /// It is the way back through these instead: of [`Canvas::backs`].
    back: u32,
    /// Something of it changes with time.
    changes: bool,
    /// Something of it moves enough to be blurred.
    moves: bool,
    /// To texels of the frame, at the shutter's start, its middle and end.
    at: [ops::Affine; 3],
}

/// Layers that are faded, changed or joined.
#[derive(Debug, Clone, Copy)]
struct Scope {
    kind: u32,
    parent: u32,
    depth: u32,
    /// Its params: of [`Look::words`].
    params: (u32, u32),
    /// Where its own space is (one that looks at places: a crop).
    way: u32,
    /// What its params are at the samples, when they jump.
    varies: Varies,
    /// Something that is blurred is in it.
    each: bool,
}

impl Scope {
    /// It cuts what is in it at an edge of its own space.
    fn crops(&self) -> bool {
        self.kind & 127 == paint::CHANGE && self.kind >> 8 == 7
    }
}

/// Params that jump during the shutter.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Varies {
    No,
    /// A fade: so much of [`Look::fades`].
    Fade(f32, u32),
    /// Those of an op, on a clock.
    Op(u32, u32),
}

/// A light, and what it is under.
#[derive(Debug, Clone)]
struct Shining {
    op: u32,
    way: u32,
    /// What says its own time.
    clock: u32,
}

/// What of a canvas is drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Leaf {
    Shape(u32),
    Soft(u32),
    Made(u32),
    Picture(u32),
    /// A picture on its quad: of [`Canvas::pins`].
    Pin(u32),
}

/// A layer that shows.
#[derive(Debug, Clone)]
struct Thing {
    what: Leaf,
    way: u32,
    scope: u32,
    light: u32,
    /// Which of the times its limb is under the light it is part of.
    limb: u32,
    /// How much of it shows at the frame's time.
    fade: f32,
    /// The part of that which does not jump, and what does: of
    /// [`Look::fades`].
    steady: f32,
    varies: u32,
    /// A part of a limb that does not show, but cuts the light on those that
    /// do.
    gone: bool,
    /// Drawn where it is at every sample.
    each: bool,
    /// An edge that goes cuts it.
    cut_by: bool,
    /// It goes somewhere itself, or is carried: it is not only cut or lit by
    /// what does.
    goes: bool,
    /// So many times as far as what is seen: in as many parts of the shutter
    /// it holds still ([`Look::stops`]).
    spans: f64,
    /// How much of it shows is another at every sample: it comes or goes within
    /// the shutter.
    flashes: bool,
    /// Its outline differs from sample to sample (or where its gradient is).
    morphs: bool,
    /// How many outlines do for all samples, each for those in its part of the
    /// shutter; [`NONE`]: each has its own.
    outlines: u32,
    /// Of a shape, to texels of the frame at the shutter's start, its middle and
    /// end, and which outline it has then.
    at: [ops::Affine; 3],
    keys: [u64; 3],
    /// Which lines it is drawn with: a size's, and where it is seen if no others are
    /// cut ([`Look::view`]).
    level: i32,
    view: Option<Patch>,
    cut: Option<Arc<Cut>>,
    /// Its lines at the shutter's start and end, when it goes straight from
    /// the ones to the others.
    ends: Option<[Arc<Cut>; 2]>,
    /// How far its outline goes, and how far off halfway its middle is, in its
    /// own px, when that is known.
    far: Option<[f64; 2]>,
    /// How it is blurred.
    soft: Option<Softly>,
}

impl Thing {
    /// Is drawn with these.
    fn take(&mut self, lines: Lines) {
        let b = match lines {
            Lines::One(c) => {
                self.cut = Some(c);
                return;
            }
            Lines::Bent(b) => b,
        };
        let [start, mid, end] = &b.cuts;
        let straight = b
            .goes
            .is_some_and(|[_, off]| off * cuts::level_scale(self.level) <= BENDS);
        self.far = b.goes;
        if b.alike && straight {
            self.ends = Some([start.clone(), end.clone()]);
        }
        // (A line that is drawn from some instant of the shutter on is nothing yet at
        // the frame's time.)
        let some = [mid, end, start].into_iter().find(|c| !c.lines.lines.is_empty());
        self.cut = Some(some.unwrap_or(mid).clone());
    }
}

/// The picture of its own a blurred shape is drawn into.
#[derive(Debug, Clone, Copy)]
struct Softly {
    /// From its outline to where it is blurred the same all around (no move).
    turn: ops::Affine,
    back: ops::Affine,
    /// Texels of the picture a px there.
    density: f64,
    /// How far it is spread (px there).
    sigma: f64,
}

impl Softly {
    /// From its outline to the picture's texels (no move).
    fn onto(&self) -> ops::Affine {
        ops::Affine::scale(self.density, self.density).mul(self.turn)
    }

    /// How far (px there) it is spread at most.
    fn reach(&self) -> f64 {
        3.0 * self.sigma
    }
}

/// Texels a px a blur of `sigma` px is drawn with where it is shown `stretch`
/// times its size, and how far it is spread there; none when that is not
/// seen. (In steps of two: a picture lasts while a camera zooms.)
fn density(sigma: f64, stretch: f64) -> Option<(f64, f64)> {
    let step = |v: f64| v.log2().ceil().exp2();
    let on = sigma * stretch;
    if !(on.is_finite() && on >= SHARP) {
        return None;
    }
    // It is as wide as a texel of the frame more, as edges are there, and
    // drawn as finely as curves between its texels need it.
    let texel = 1.0 / stretch.log2().round().exp2();
    let sigma = sigma.hypot(0.29 * texel);
    let least = if on >= 1.0 { 2.0 } else { 1.5 };
    Some((step(least / sigma), sigma))
}

/// How a canvas shows on the frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Seen {
    /// All that reads it while the shutter is open does so in here (texels).
    pub on: [f64; 4],
    /// Nothing outside this is drawn: that, and what a picture that is kept may
    /// be read of at another frame.
    pub drawn: [f64; 4],
    /// How many times larger than it is drawn the frame shows it.
    pub larger: f64,
    /// How far (texels of the frame) what is blurred goes at least.
    pub least: f64,
    /// How many samples the document asks for at least.
    pub fewest: u32,
}

impl Seen {
    /// The part of `b` that is seen.
    fn part(&self, b: [f64; 4]) -> Option<[f64; 4]> {
        self.near(b, [0.0; 2])
    }

    /// The part of `b` that is seen, or is no farther out of that than `more`.
    fn near(&self, b: [f64; 4], more: [f64; 2]) -> Option<[f64; 4]> {
        part_near(b, self.on, more)
    }

    /// Whether any of `b` is drawn, or is no farther out of that than `more`.
    fn draws(&self, b: [f64; 4], more: [f64; 2]) -> bool {
        part_near(b, self.drawn, more).is_some()
    }

    /// How many times as far as what is seen that is which goes `far` (texels)
    /// while the shutter is open. (All that comes to 1 is blurred.)
    fn spans(&self, far: f64) -> f64 {
        far * self.larger / self.least
    }

    fn blurs(&self, far: f64) -> bool {
        self.spans(far) >= 1.0
    }

    /// How many times what goes so far (in spans) is drawn for `samples` samples
    /// ([`paint::stops`]).
    fn stops(&self, spans: f64, samples: usize) -> usize {
        paint::stops(spans.max(self.fewest as f64), samples)
    }
}

/// The part of `b` that is in `on`, or no farther out of it than `more`.
fn part_near(b: [f64; 4], [x0, y0, x1, y1]: [f64; 4], [x, y]: [f64; 2]) -> Option<[f64; 4]> {
    let b = [b[0].max(x0 - x), b[1].max(y0 - y), b[2].min(x1 + x), b[3].min(y1 + y)];
    (b[0] < b[2] && b[1] < b[3]).then_some(b)
}

/// How a canvas reads one of its pictures.
#[derive(Debug, Clone)]
pub(crate) struct Reading {
    /// Which of its inputs that is.
    pub picture: usize,
    /// What of it is read (frame px), when that is only what is put on quads.
    pub on_quads: Option<ops::Rect>,
    /// How it goes, when it is not drawn at every sample.
    pub carry: Option<Carry>,
}

/// Layers that follow one another and go as one while the shutter is open: they
/// are drawn once, at the frame's own time, into a picture of their own, which
/// is put where they are at each sample.
#[derive(Debug, Clone)]
pub(crate) struct Plate {
    /// Of [`Look::things`].
    things: Range<usize>,
    /// The scope they are all in.
    scope: u32,
    /// How they go; none when they hold still.
    pub goes: Option<Goes>,
    /// How many times as far as what is seen.
    spans: f64,
    /// Where they are at the frame's time, in the part of it that is drawn
    /// (texels).
    pub bounds: ops::Rect,
}

/// What of a canvas a scene is of.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Of<'a> {
    /// All of it, of these plates their pictures.
    All(&'a [Plate]),
    /// One of them, at the frame's time.
    One(&'a Plate),
}

/// What is drawn of that, one over the other: a thing or a plate's picture.
#[derive(Clone, Copy)]
enum Layer<'a> {
    Thing(&'a Thing),
    Plate(usize, &'a Plate),
}

impl Layer<'_> {
    fn scope(&self) -> u32 {
        match self {
            Layer::Thing(x) => x.scope,
            Layer::Plate(_, p) => p.scope,
        }
    }

    fn thing(&self) -> Option<&Thing> {
        match self {
            Layer::Thing(x) => Some(x),
            Layer::Plate(..) => None,
        }
    }
}

/// All that a canvas shows at a frame, before it is known how many samples
/// that takes.
#[derive(Debug)]
pub(crate) struct Look {
    canvas: Arc<Canvas>,
    /// What moves all of it, the outermost first.
    outer: Vec<Arc<Over>>,
    fmt: ultrafast_graph::Format,
    px: f64,
    pub seen: Seen,
    at: Three,
    /// From when to when it is known to show the same.
    holds: Option<[f64; 2]>,
    /// No other has this number, but it itself at a later frame at which its picture
    /// is the same.
    pub mark: u64,
    ways: Vec<Way>,
    things: Vec<Thing>,
    scopes: Vec<Scope>,
    lights: Vec<Shining>,
    /// Limbs: which light, which copy, which limb.
    limbs: Vec<(u32, u32, u32)>,
    words: Vec<f32>,
    /// Fades that jump during the shutter: which, on which clock, and the one
    /// each is in.
    fades: Vec<(u32, u32, u32)>,
    /// Crops that change: where each is, and what of that it shows (x, y, how
    /// wide, how high).
    crops: Vec<(u32, [[f64; 4]; 3])>,
    /// The ways to what has no bounds of its own.
    endless: Vec<u32>,
    /// Its pictures that are not drawn at every sample: how each goes.
    carried: HashMap<u32, Carry>,
    /// How far (texels) the fastest of it moves during the shutter.
    pub travel: f64,
    /// How long it took to work out.
    pub took: std::time::Duration,
}

/// Where a layer is on its way down the canvas.
#[derive(Clone, Copy)]
struct Under {
    way: u32,
    scope: u32,
    light: u32,
    /// How much of it shows, but for fades that jump: of [`Look::fades`].
    fade: f32,
    varies: u32,
    /// Nothing of it shows.
    gone: bool,
    /// It is cut by edges that move.
    each: bool,
}

impl Under {
    /// All of it shows.
    fn full(&self) -> bool {
        self.fade == 1.0 && self.varies == NONE
    }
}

/// The local time of a chain of clocks at `t` on a frame at `frame`; none
/// outside its window.
fn on_clock(chain: &[Timing], t: f64, frame: f64) -> Option<f64> {
    ultrafast_graph::resolve_chain_at(chain, t, frame)
}

/// How a layer goes over what is below it.
#[derive(Debug, Clone, Copy, PartialEq)]
enum How {
    Over,
    /// As one: some of it is blended in it.
    Apart,
    Blend(Blend),
}

/// Where a shape is during the shutter.
struct On {
    /// It is drawn at every sample.
    goes: bool,
    /// Its outline is another at each.
    morphs: bool,
    /// See [`Thing`].
    at: [ops::Affine; 3],
    keys: [u64; 3],
}

/// Walks a canvas's steps at a frame.
struct Walk<'a> {
    c: &'a Canvas,
    look: Look,
    /// Each clock's own times, once asked for.
    clocks: Vec<Option<Option<Three>>>,
    limb_ids: HashMap<(u32, u32, u32), u32>,
    /// How often a shape was met under a light: its limb's copy.
    met: HashMap<(u32, u32), u32>,
}

impl Look {
    /// What `canvas`, moved by `outer` (the outermost first), shows on the
    /// frame at `at[1]`, whose shutter is open from `at[0]` to `at[2]`, in
    /// texels of `px` px.
    pub(super) fn at(
        canvas: &Arc<Canvas>,
        outer: Vec<Arc<Over>>,
        fmt: ultrafast_graph::Format,
        px: f64,
        seen: Seen,
        at: Three,
    ) -> Result<Look, RenderError> {
        let start = Instant::now();
        let device = ops::Affine::scale(1.0 / px, 1.0 / px);
        let clocks = vec![None; canvas.clocks.len() + outer.len()];
        let over = outer.len() as u32;
        let look = Look {
            canvas: canvas.clone(),
            outer,
            fmt,
            px,
            seen,
            at,
            holds: None,
            mark: next_mark(),
            ways: vec![Way {
                parent: 0,
                what: NONE,
                clock: 0,
                back: NONE,
                changes: false,
                moves: false,
                at: [device; 3],
            }],
            things: Vec::new(),
            scopes: vec![Scope {
                kind: paint::FADE,
                parent: 0,
                depth: 0,
                params: (0, 0),
                way: 0,
                varies: Varies::No,
                each: false,
            }],
            lights: Vec::new(),
            limbs: Vec::new(),
            words: Vec::new(),
            fades: Vec::new(),
            crops: Vec::new(),
            endless: Vec::new(),
            carried: HashMap::new(),
            travel: 0.0,
            took: Default::default(),
        };
        let mut w = Walk {
            c: canvas,
            look,
            clocks,
            limb_ids: HashMap::new(),
            met: HashMap::new(),
        };
        let mut way = 0;
        for k in 0..over {
            let clock = canvas.clocks.len() as u32 + k;
            if let Some(t) = w.on(clock) {
                way = w.way(way, clock, canvas.moves.len() as u32 + k, t);
            }
        }
        let top = Under {
            way,
            scope: 0,
            light: UNLIT,
            fade: 1.0,
            varies: NONE,
            gone: false,
            each: false,
        };
        w.steps(0, canvas.steps.len(), top)?;
        let mut look = w.look;
        look.forget_gone();
        look.cut()?;
        look.only_seen();
        look.rest();
        look.join_limbs();
        look.measure();
        look.calm()?;
        look.settle()?;
        look.took = start.elapsed();
        Ok(look)
    }

    /// Makes it what `canvas` shows at another frame, as [`Look::at`] has these, if
    /// that is the same but for where a light over it is; else it stays what it was.
    /// Returns whether it is.
    pub(super) fn again(&mut self, canvas: &Arc<Canvas>, outer: &[Arc<Over>], px: f64, seen: Seen, at: Three) -> bool {
        let alike = Arc::ptr_eq(&self.canvas, canvas)
            && self.outer.len() == outer.len()
            && self.outer.iter().zip(outer).all(|(a, b)| Arc::ptr_eq(a, b))
            // (However large it is shown, what goes nowhere isn't blurred.)
            && (self.px, Seen { larger: seen.larger, ..self.seen }) == (px, seen)
            && self.carried.is_empty();
        let holds = |from: f64, to: f64| {
            canvas.holds(from, to) && outer.iter().all(|o| super::holds(&o.chain, &o.changes, from, to))
        };
        let [from, to] = self.holds.unwrap_or([self.at[0], self.at[2]]);
        let (first, last) = (from.min(at[0]), to.max(at[2]));
        // (What is known already isn't asked again.)
        let same = alike
            && match self.holds {
                None => holds(first, last),
                Some(_) => (last == to || holds(to, last)) && (first == from || holds(first, from)),
            };
        if !same {
            return false;
        }
        (self.holds, self.at, self.seen) = (Some([first, last]), at, seen);
        let mut same = true;
        for k in 0..self.lights.len() {
            let way = self.lights[k].way as usize;
            let Way { parent, back, .. } = self.ways[way];
            if back != NONE {
                let was = self.falls(k);
                self.ways[way] = self.way_back(parent, back);
                same &= self.falls(k) == was;
            }
        }
        if !same {
            self.mark = next_mark();
        }
        true
    }

    /// Whether it is all that `new`, worked out for the same frame, is.
    #[cfg(any(test, debug_assertions))]
    pub(super) fn is_as(&self, new: &Look) -> bool {
        let all = |l: &Look| {
            let things = l.things.iter().map(|x| Thing {
                cut: None,
                ends: None,
                ..x.clone()
            });
            let things: Vec<Thing> = things.collect();
            let of = (l.seen, l.at, &l.ways, things, &l.scopes, &l.lights, &l.limbs, &l.words);
            format!("{of:?} {:?}", (&l.fades, &l.crops, &l.endless, l.travel))
        };
        // (Its lines may have been made again: the same ones.)
        let lines = |l: &Look| {
            let of = |x: &Thing| x.cut.as_ref().map(|c| (c.lines.lines.clone(), c.lines.middle));
            l.things.iter().map(of).collect::<Vec<_>>()
        };
        all(self) == all(new) && lines(self) == lines(new)
    }

    /// How light `k` falls on what holds still (its numbers' bits: see
    /// [`falls`]).
    fn falls(&self, k: usize) -> Option<[u32; 3]> {
        let sh = &self.lights[k];
        let node = &self.canvas.ops[sh.op as usize].node;
        let t = self.local(sh.clock, self.at[1]);
        let to = &self.ways[sh.way as usize].at[1];
        falls(node, t, self.shines_from(node, t), to).map(|v| v.map(f32::to_bits))
    }

    /// The frame's time.
    pub fn time(&self) -> f64 {
        self.at[1]
    }

    /// How many layers it has.
    pub fn layers_shown(&self) -> usize {
        self.shown().count()
    }

    /// How many layers it takes to find what it shows at the next frame. (Nearly
    /// nothing if it has held still.)
    pub fn work(&self) -> usize {
        match self.holds {
            None => self.things.len(),
            Some(_) => 0,
        }
    }

    /// Whether any of it moves enough to be blurred.
    pub fn moves(&self) -> bool {
        self.shown().any(|x| x.each)
    }

    /// How many of its layers do.
    pub fn movers(&self) -> usize {
        self.shown().filter(|x| x.each).count()
    }

    /// Whether it moves its picture `k`.
    pub fn moves_picture(&self, k: usize) -> bool {
        let of = |x: &Thing| match x.what {
            Leaf::Pin(p) => Some(self.canvas.pins[p as usize].picture as usize),
            _ => None,
        };
        self.shown().any(|x| x.each && of(x) == Some(k))
    }

    /// Whether all of it that moves, and its pictures `over`, lies over its
    /// pictures `under`.
    pub fn lies_over(&self, over: &[usize], under: &[usize]) -> bool {
        let among = |x: &Thing, of: &[usize]| self.shows(x).is_some_and(|k| of.contains(&(k as usize)));
        // The scope those below are in so far, and whether anything was over them.
        let (mut below, mut above) = (None, false);
        self.shown().all(|x| {
            if among(x, under) {
                below = Some(below.map_or(x.scope, |s| self.both(s, x.scope)));
                return !above && !x.each;
            }
            if !x.each && !among(x, over) {
                return true;
            }
            above = true;
            // (Two that are joined by a function of both don't lie over one another.)
            below.is_some_and(|s| self.scopes[self.both(s, x.scope) as usize].kind & 127 != paint::BOTH)
        })
    }

    fn shown(&self) -> impl Iterator<Item = &Thing> {
        self.things.iter().filter(|x| !x.gone)
    }

    /// The pictures it shows, by number.
    pub fn pictures(&self) -> Vec<usize> {
        self.reads(Of::All(&[])).into_iter().map(|r| r.picture).collect()
    }

    /// The layers `of` it, from the bottom up.
    fn layers<'a>(&'a self, of: Of<'a>) -> Vec<Layer<'a>> {
        let (all, plates) = match of {
            Of::All(p) => (0..self.things.len(), p),
            Of::One(p) => (p.things.clone(), &[][..]),
        };
        let mut out = Vec::with_capacity(all.len());
        let mut at = all.start;
        for (k, p) in plates.iter().enumerate() {
            out.extend(self.things[at..p.things.start].iter().map(Layer::Thing));
            out.push(Layer::Plate(k, p));
            at = p.things.end;
        }
        out.extend(self.things[at..all.end].iter().map(Layer::Thing));
        out
    }

    /// The scopes that hold any of these, which are in the scope `root`: which one
    /// of them each is, the outer ones first. ([`NONE`]: it holds none.)
    fn numbers(&self, layers: &[Layer], root: u32) -> Vec<u32> {
        let mut out = vec![NONE; self.scopes.len()];
        out[root as usize] = 0;
        for l in layers {
            let mut s = l.scope() as usize;
            while out[s] == NONE {
                out[s] = 0;
                s = self.scopes[s].parent as usize;
            }
        }
        // (A scope comes after the one it is in.)
        let mut n = 0;
        for (_, k) in out
            .iter_mut()
            .enumerate()
            .filter(|(s, k)| **k != NONE && *s != root as usize)
        {
            n += 1;
            *k = n;
        }
        out
    }

    /// The pictures `of` it, and how each is read.
    pub fn reads(&self, of: Of) -> Vec<Reading> {
        // (A plate is drawn at the frame's time: all of it is where it is.)
        let still = matches!(of, Of::One(_));
        let layers = self.layers(of);
        let pin = |k: u32| &self.canvas.pins[k as usize];
        let read = |x: &Thing| {
            let some = match x.what {
                Leaf::Pin(k) => {
                    let p = pin(k);
                    let node = &self.canvas.ops[p.op as usize].node;
                    let at = |t: f64| {
                        let [x, y, w, h] = ops::pinned_rect(node, &self.fmt, self.local(p.clock, t));
                        [x.min(x + w), y.min(y + h), x.max(x + w), y.max(y + h)]
                    };
                    Some(match p.moves {
                        true => self.at.iter().map(|&t| at(t)).fold(ops::EMPTY, ops::union),
                        false => at(self.at[1]),
                    })
                }
                _ => None,
            };
            let picture = self.shows(x)?;
            Some(Reading {
                picture: picture as usize,
                on_quads: some,
                carry: self.carried.get(&picture).filter(|_| !still).cloned(),
            })
        };
        let mut all: Vec<Reading> = layers.iter().filter_map(Layer::thing).filter_map(read).collect();
        all.sort_unstable_by_key(|r| r.picture);
        all.dedup_by(|b, a| {
            let same = a.picture == b.picture;
            if same {
                a.on_quads = a.on_quads.zip(b.on_quads).map(|(a, b)| ops::union(a, b));
            }
            same
        });
        all
    }

    /// Which picture a thing shows.
    fn shows(&self, x: &Thing) -> Option<u32> {
        match x.what {
            Leaf::Picture(k) => Some(k),
            Leaf::Pin(k) => Some(self.canvas.pins[k as usize].picture),
            _ => None,
        }
    }

    /// Where what goes so was drawn, at the frame's time, that is in `r` at any of
    /// `times` (texels).
    pub fn was(&self, goes: &Goes, times: &[f64], r: ops::Rect) -> ops::Rect {
        from_there(times.iter().map(|&t| self.on_way(goes, t)), r)
    }

    /// Its picture `k` is not drawn at every sample: `carry` says when, and where
    /// it is then. Returns whether any of it shows.
    pub fn carry(&mut self, k: usize, carry: &Carry) -> bool {
        let k = k as u32;
        let these: Vec<bool> = self.things.iter().map(|x| self.shows(x) == Some(k)).collect();
        let any = these.contains(&true);
        if !any {
            return false;
        }
        let spans = self.seen.spans(self.goes(&carry.goes, self.seen.on));
        let goes = spans >= 1.0 || carry.pieces() > 1;
        for (x, _) in self.things.iter_mut().zip(&these).filter(|(_, t)| **t) {
            // (On a quad it goes another way.)
            let spans = if matches!(x.what, Leaf::Picture(_)) {
                spans
            } else {
                f64::INFINITY
            };
            x.spans = if x.goes || x.each { f64::INFINITY } else { spans };
            (x.goes, x.each) = (x.goes || goes, x.each || goes);
        }
        self.carried.insert(k, carry.clone());
        self.hold_each();
        true
    }

    /// How its picture `k` goes, if that is not drawn at every sample.
    pub fn carried(&self, k: usize) -> Option<&Carry> {
        self.carried.get(&(k as u32))
    }

    /// How all it shows goes while the shutter is open, if that goes as one, and
    /// where it is. `of`: the same of each of its pictures.
    pub fn motion(&self, of: &dyn Fn(usize) -> Going) -> Result<Going, RenderError> {
        // (What is just outside comes in.)
        let more = [self.travel + 2.0; 2];
        let mut all: Vec<Going> = Vec::with_capacity(self.things.len());
        let mut lit: Vec<&Thing> = Vec::new();
        let mut scopes = vec![false; self.scopes.len()];
        for x in &self.things {
            let goes = match x.flashes {
                true => Motion::Own,
                false => self.goes_as(x, of)?,
            };
            let b = self
                .where_it_shows(x, &|k| of(k).1)
                .map_or(self.seen.on, |b| self.seen.near(b, more).unwrap_or(b));
            match goes {
                Motion::Own => return Ok((Motion::Own, self.seen.on)),
                Motion::Any => {}
                _ => all.push((goes, b)),
            }
            if x.light != UNLIT {
                lit.push(x);
            }
            let mut s = x.scope as usize;
            while !std::mem::replace(&mut scopes[s], true) {
                s = self.scopes[s].parent as usize;
            }
        }
        for (s, _) in self.scopes.iter().zip(scopes).filter(|(s, used)| *used && s.crops()) {
            all.push(self.crop_as(s)?);
        }
        let goes = Motion::all(&all);
        let goes = match goes {
            Motion::As(m, wants) => {
                let lights = lit.iter().map(|x| self.lit_along(x, &m)).fold(0.0, f64::max);
                match wants + lights {
                    n if n.is_finite() => Motion::As(m, n),
                    _ => Motion::Own,
                }
            }
            _ => goes,
        };
        Ok((goes, all.iter().fold(ops::EMPTY, |r, (_, b)| ops::union(r, *b))))
    }

    /// Where a thing is at the frame's time, if that is known. `of`: where its
    /// pictures show anything.
    fn where_it_shows(&self, x: &Thing, of: &dyn Fn(usize) -> ops::Rect) -> Option<ops::Rect> {
        match (self.boxes(x), x.what) {
            (Some([_, b, _]), _) => Some(b),
            (None, Leaf::Picture(k)) => Some(of(k as usize)),
            _ => None,
        }
    }

    /// Where anything it shows is (texels, at the frame's time). `of`: the same of
    /// each of its pictures.
    pub fn on(&self, of: &dyn Fn(usize) -> ops::Rect) -> ops::Rect {
        self.shows_in(|x| self.where_it_shows(x, of).unwrap_or(self.seen.on))
    }

    /// Where any of it may be seen while the shutter is open. `of`: the same of
    /// each of its pictures, or where one was drawn that it moves itself.
    pub fn over(&self, of: &dyn Fn(usize) -> ops::Rect) -> ops::Rect {
        let one = |x: &Thing| match (self.boxes(x), x.what) {
            (Some(b), _) => carry::swept(b),
            (None, Leaf::Picture(k)) => match self.carried.get(&k) {
                Some(c) => carry::swept(c.goes.map(|m| carry::moved(&m, of(k as usize)))),
                None => of(k as usize),
            },
            _ => ops::UNBOUNDED,
        };
        self.shows_in(|x| one(x))
    }

    /// Where anything shows of its things, each of which is where `at` says.
    fn shows_in(&self, at: impl Fn(&Thing) -> ops::Rect) -> ops::Rect {
        let scopes = self.scopes.iter().map(|s| (s.kind, s.parent));
        paint::shows_in(scopes, self.things.iter().map(|x| (x.scope, at(x))))
    }

    /// How a thing goes.
    fn goes_as(&self, x: &Thing, of: &dyn Fn(usize) -> Going) -> Result<Motion, RenderError> {
        let way = &self.ways[x.way as usize].at;
        // (What fades or changes its color slowly looks as it does on average.)
        let turns = |v: [Vec<f32>; 3]| (0..v[1].len()).any(|k| leaps([v[0][k], v[1][k], v[2][k]]));
        Ok(match (x.what, self.outlined(x)) {
            (Leaf::Picture(k), _) => of(k as usize).0,
            (Leaf::Pin(k), _) => {
                let p = &self.canvas.pins[k as usize];
                match of(p.picture as usize).0 {
                    Motion::Any | Motion::Still => {}
                    _ => return Ok(Motion::Own),
                }
                let node = &self.canvas.ops[p.op as usize].node;
                let on = |k: usize| {
                    let pin = ops::pin(node, &self.fmt, self.local(p.clock, self.at[k]))?;
                    Some((pin.quad.map(|q| way[k].apply(q[0], q[1])), pin.source))
                };
                let (Some(a), Some(m), Some(b)) = (on(0), on(1), on(2)) else {
                    return Ok(Motion::Own);
                };
                match (carries(&m.0, &a.0), carries(&m.0, &b.0)) {
                    (Some(a1), Some(b1)) if a.1 == m.1 && b.1 == m.1 => Motion::of(&[a1, ops::Affine::IDENTITY, b1]),
                    _ => Motion::Own,
                }
            }
            (Leaf::Made(k), _) => {
                let m = &self.canvas.made[k as usize];
                let op = &self.canvas.ops[m.op as usize];
                if m.kind.is_none() {
                    return Ok(Motion::Any);
                }
                if x.morphs || x.goes && op.changes && self.op_turns(m.op, m.clock)? {
                    return Ok(Motion::Own);
                }
                Motion::of(way)
            }
            (_, Some(s)) => {
                if s.retextured() {
                    return Ok(Motion::Own);
                }
                if s.color.is_none() {
                    let [a, m, b] = self.at.map(|t| self.color(s, t).map(|c| c.to_vec()));
                    if turns([a?, m?, b?]) || self.strays(s) {
                        return Ok(Motion::Own);
                    }
                }
                let goes = Motion::of(&x.at);
                // (Its outline may change less than can be seen.)
                if x.morphs {
                    // (From what it is at the frame's time.)
                    let far = x
                        .far
                        .map_or(f64::INFINITY, |[far, off]| (far / 2.0 + off) * x.at[1].stretch().0);
                    let gone = match (&goes, &x.cut) {
                        (Motion::As(..), Some(c)) => self.goes(&x.at, cuts::bounds_of(c, &x.at[1])),
                        _ => 0.0,
                    };
                    return Ok(goes.off(far, gone));
                }
                goes
            }
            _ => Motion::Own,
        })
    }

    /// How the edges of a crop go, and where they are (texels).
    fn crop_as(&self, s: &Scope) -> Result<(Motion, ops::Rect), RenderError> {
        let way = &self.ways[s.way as usize].at;
        let of = |k: usize| -> Result<ops::Affine, RenderError> {
            let v = match s.varies {
                Varies::Op(what, clock) => self.params(what, self.local(clock, self.at[k]))?,
                _ => self.words[s.params.0 as usize..][..4].to_vec(),
            };
            let [x, y, w, h] = [0, 1, 2, 3].map(|k| v[k] as f64);
            Ok(way[k].mul(ops::Affine([w, 0.0, 0.0, h, x, y])))
        };
        let at = [of(0)?, of(1)?, of(2)?];
        let b = on_frame([0.0, 0.0, 1.0, 1.0], &at[1]);
        Ok((Motion::of(&at), self.seen.near(b, [self.travel + 2.0; 2]).unwrap_or(b)))
    }

    /// Into how many pieces the shutter is to be cut for the light on a thing to look
    /// the same in each where `goes` puts it ([`carry::pieces`]): what it lights goes
    /// as far in as it is wide, away from the light.
    fn lit_along(&self, x: &Thing, goes: &Goes) -> f64 {
        let (Some(s), Some(c)) = (self.outlined(x), &x.cut) else {
            return 0.0;
        };
        let sh = &self.lights[x.light as usize];
        let node = &self.canvas.ops[sh.op as usize].node;
        let t = self.local(sh.clock, self.at[1]);
        let width = self.light_width(x, s, &x.at[1], self.at[1]);
        let to = &self.ways[sh.way as usize].at;
        let place = self.shines_from(node, t);
        let b = cuts::bounds_of(c, &x.at[1]);
        let mid = ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0);
        let off = |k: usize| match ops::text(node, "kind") == Some("point") {
            true => {
                let (p, q) = (to[1].apply(place[0], place[1]), to[k].apply(place[0], place[1]));
                let (u, v) = goes[k].apply(p.0, p.1);
                let far = (p.0 - p.0.clamp(b[0], b[2])).hypot(p.1 - p.1.clamp(b[1], b[3]));
                width * (u - q.0).hypot(v - q.1) / far.max(width).max(1.0)
            }
            false => {
                let unit = |m: &ops::Affine| {
                    let ((x, y), (u, v)) = (m.apply(0.0, 0.0), m.apply(place[0], place[1]));
                    let long = (u - x).hypot(v - y).max(1e-12);
                    ((u - x) / long, (v - y) / long)
                };
                let (a, b) = (unit(&goes[k].mul(to[1])), unit(&to[k]));
                width * (a.0 - b.0).hypot(a.1 - b.1)
            }
        };
        let gone = |k: usize| {
            let (u, v) = goes[k].apply(mid.0, mid.1);
            (u - mid.0).hypot(v - mid.1)
        };
        carry::pieces(off(0).max(off(2)), gone(0).max(gone(2)))
    }

    /// How far in (texels) the light on a thing goes, or its shade, where `at` puts
    /// it at the instant `t`: as far as shape `s` says, or its light.
    fn light_width(&self, x: &Thing, s: &Shape, at: &ops::Affine, t: f64) -> f64 {
        if x.light == UNLIT {
            return 0.0;
        }
        let sh = &self.lights[x.light as usize];
        let node = &self.canvas.ops[sh.op as usize].node;
        let on = self.local(sh.clock, self.at[1]);
        let own = |k: usize| s.lit.as_deref().and_then(|o| o.widths[k].as_ref());
        let width = |k: usize, name: &str, most: f64| match own(k) {
            Some(w) => w.at(self.local(s.clock, t))[0],
            None => light::num(node, name, on, most),
        };
        let all = [width(0, "lit_width", LIT_WIDTH), width(1, "shade_width", SHADE_WIDTH)];
        all.into_iter().fold(0.0, f64::max) * scale_of(at)
    }

    /// Where a point light is, or which way another shines (its own space).
    fn shines_from(&self, node: &Node, t: f64) -> [f64; 2] {
        let center = [self.fmt.width as f64 / 2.0, self.fmt.height as f64 / 2.0];
        match ops::text(node, "kind") == Some("point") {
            true => {
                let v = node
                    .params
                    .get("light")
                    .and_then(|p| p.eval(t))
                    .unwrap_or(center.to_vec());
                [
                    v.first().copied().unwrap_or(center[0]),
                    v.get(1).copied().unwrap_or(center[1]),
                ]
            }
            false => {
                let a = light::num(node, "angle", t, -120.0).to_radians();
                [a.cos(), a.sin()]
            }
        }
    }

    /// The chain of a clock.
    fn chain(&self, clock: u32) -> &[Timing] {
        let own = &self.canvas.clocks;
        match own.get(clock as usize) {
            Some(c) => c,
            None => &self.outer[clock as usize - own.len()].chain,
        }
    }

    /// What undoes the transforms [`Canvas::backs`] `back` at the instant `t`
    /// (nothing has any size where that can't be).
    fn undone(&self, back: u32, t: f64) -> ops::Affine {
        let all = self.canvas.backs[back as usize].iter();
        let all = all.fold(ops::Affine::IDENTITY, |m, &(what, clock)| {
            let of = &self.canvas.moves[what as usize];
            match (clock, on_clock(self.chain(clock), t, self.at[1])) {
                (0, _) => m.mul(of.what.at(t)),
                (_, Some(t)) => m.mul(of.what.at(t)),
                (_, None) => m,
            }
        });
        all.inverse().unwrap_or(ops::Affine([0.0; 6]))
    }

    fn moved_by(&self, what: u32) -> &Move {
        let own = &self.canvas.moves;
        match own.get(what as usize) {
            Some(m) => m,
            None => &self.outer[what as usize - own.len()].what,
        }
    }

    /// The way back from `parent` to the light over the canvas, through the
    /// transforms between them ([`Canvas::backs`] `back`).
    fn way_back(&self, parent: u32, back: u32) -> Way {
        // (Those outside their windows are none.)
        let on = |clock: u32| clock == 0 || on_clock(self.chain(clock), self.at[1], self.at[1]).is_some();
        let changes = self.canvas.backs[back as usize]
            .iter()
            .any(|&(what, clock)| self.canvas.moves[what as usize].changes && on(clock));
        let outer = &self.ways[parent as usize];
        let own = match changes {
            true => at_each(self.at, |t| self.undone(back, t)),
            false => [self.undone(back, self.at[1]); 3],
        };
        let at = match changes || outer.changes {
            false => [outer.at[1].mul(own[1]); 3],
            true => std::array::from_fn(|k| outer.at[k].mul(own[k])),
        };
        Way {
            parent,
            what: NONE,
            clock: 0,
            back,
            changes: changes || outer.changes,
            moves: (changes || outer.changes) && self.drifts(&at),
            at,
        }
    }
}

impl Walk<'_> {
    /// A clock's own times at the shutter's start, middle and end; none when
    /// it is not on.
    fn on(&mut self, clock: u32) -> Option<Three> {
        if clock == 0 {
            return Some(self.look.at);
        }
        if let Some(v) = self.clocks[clock as usize] {
            return v;
        }
        let (chain, at) = (self.look.chain(clock), self.look.at);
        let v = on_clock(chain, at[1], at[1]).map(|m| {
            at_each(at, |t| match t == at[1] {
                true => m,
                false => on_clock(chain, t, at[1]).unwrap_or(m),
            })
        });
        self.clocks[clock as usize] = Some(v);
        v
    }

    /// The steps from `i` to `end`.
    fn steps(&mut self, mut i: usize, end: usize, u: Under) -> Result<(), RenderError> {
        while i < end {
            i = match self.c.steps[i] {
                Step::Shape(k) => {
                    let s = &self.c.shapes[k as usize];
                    if s.often && self.on(s.clock).is_some() {
                        self.endless(i, i + 1, u.way);
                    }
                    self.shape(k, u)?;
                    i + 1
                }
                // (Only shapes are lit.)
                Step::Made(_) | Step::Soft(_) | Step::Picture(_) | Step::Pin(_) if u.gone => i + 1,
                Step::Made(k) => {
                    self.made(k, u)?;
                    i + 1
                }
                Step::Soft(k) => {
                    self.soft(k, u)?;
                    i + 1
                }
                Step::Picture(k) => {
                    self.thing(Leaf::Picture(k), u, false);
                    i + 1
                }
                Step::Pin(k) => {
                    self.pin(k, u);
                    i + 1
                }
                Step::Layer { end, .. } | Step::Fade { end, .. } | Step::Blend { end, .. } if u.gone => {
                    self.steps(i + 1, end as usize, u)?;
                    end as usize
                }
                Step::Layer {
                    clock,
                    fade,
                    apart,
                    end,
                } => {
                    let how = if apart { How::Apart } else { How::Over };
                    match self.on(clock) {
                        Some(t) => self.faded(i + 1, end as usize, (fade, clock), t, how, u)?,
                        None => self.hidden(i + 1, end as usize, u)?,
                    }
                    end as usize
                }
                Step::Fade { clock, fade, end } => {
                    match self.on(clock) {
                        Some(t) => self.faded(i + 1, end as usize, (fade, clock), t, How::Over, u)?,
                        None => self.steps(i + 1, end as usize, u)?,
                    }
                    end as usize
                }
                Step::Blend { clock, fade, how, end } => {
                    match self.on(clock) {
                        Some(t) => self.faded(i + 1, end as usize, (fade, clock), t, How::Blend(how), u)?,
                        None => self.hidden(i + 1, end as usize, u)?,
                    }
                    end as usize
                }
                Step::Move { clock, what, end } => {
                    match self.on(clock) {
                        Some(t) => {
                            let way = self.way(u.way, clock, what, t);
                            // (Nothing of it has any size: it is nowhere.)
                            let gone = self.look.ways[way as usize].at.iter().all(|m| !shown(m));
                            if !gone {
                                self.steps(i + 1, end as usize, Under { way, ..u })?;
                            }
                        }
                        None => self.steps(i + 1, end as usize, u)?,
                    }
                    end as usize
                }
                Step::Light { end, .. } if u.gone => end as usize,
                Step::Mask { matte, end, .. } if u.gone => {
                    self.steps(i + 1, matte as usize, u)?;
                    end as usize
                }
                Step::Change { end, .. } | Step::Both { end, .. } if u.gone => {
                    self.steps(i + 1, end as usize, u)?;
                    end as usize
                }
                Step::Light { clock, what, back, end } => {
                    let light = match self.on(clock) {
                        Some(_) => {
                            let way = match back {
                                NONE => u.way,
                                b => {
                                    let way = self.look.way_back(u.way, b);
                                    self.look.ways.push(way);
                                    self.look.ways.len() as u32 - 1
                                }
                            };
                            self.look.lights.push(Shining { op: what, way, clock });
                            self.look.lights.len() as u32 - 1
                        }
                        None => UNLIT,
                    };
                    self.steps(i + 1, end as usize, Under { light, ..u })?;
                    end as usize
                }
                Step::Mask { clock, how, matte, end } => {
                    let (matte, end) = (matte as usize, end as usize);
                    if self.on(clock).is_none() {
                        self.steps(i + 1, matte, u)?;
                    } else {
                        let wants = if how.wants() { paint::WANTS } else { 0 };
                        let u = self.within(paint::FADE | wants, u);
                        self.steps(i + 1, matte, u)?;
                        let one = self.word(&[1.0]);
                        let over = self.scope(paint::MATTE | (how as u32) << 8, u, one);
                        self.steps(
                            matte,
                            end,
                            Under {
                                scope: over,
                                light: UNLIT,
                                ..u
                            },
                        )?;
                    }
                    end
                }
                Step::Change { clock, what, end } => {
                    match self.on(clock) {
                        Some(t) => {
                            let f = function(self.c.ops[what as usize].def);
                            let u = self.fading(u);
                            let u = self.changing(paint::CHANGE | f << 8, u, (what, clock), t)?;
                            self.steps(i + 1, end as usize, u)?;
                        }
                        None => self.steps(i + 1, end as usize, u)?,
                    }
                    end as usize
                }
                Step::Both {
                    clock,
                    what,
                    front,
                    end,
                } => {
                    let (front, end) = (front as usize, end as usize);
                    match self.on(clock) {
                        Some(t) => {
                            let op = &self.c.ops[what as usize];
                            let f = function(op.def);
                            // (Where its front is nothing, so is all of it.)
                            let wants = match op.def.name {
                                "composite" => matches!(ops::text(&op.node, "operator"), Some("in" | "multiply")),
                                _ => false,
                            };
                            let wants = if wants { paint::WANTS } else { 0 };
                            let u = self.fading(u);
                            let u = self.changing(paint::BOTH | wants | f << 8, u, (what, clock), t)?;
                            self.steps(i + 1, front, u)?;
                            let one = self.word(&[1.0]);
                            let scope = self.scope(paint::FRONT, u, one);
                            self.steps(front, end, Under { scope, ..u })?;
                        }
                        None => self.steps(i + 1, front, u)?,
                    }
                    end
                }
            };
        }
        Ok(())
    }

    /// The steps from `i` to `end`, faded by `fade` (on a clock, whose times
    /// are `t`) and laid `how` over what is below them.
    fn faded(
        &mut self,
        i: usize,
        end: usize,
        (fade, clock): (u32, u32),
        t: Three,
        how: How,
        u: Under,
    ) -> Result<(), RenderError> {
        let f = &self.c.fades[fade as usize];
        let k = f.at(t[1]);
        let varies = f.0.changes() && !same(&t);
        let u = match varies && (jumps(f.at(t[0]), k, f.at(t[2])) || f.strays(t)) {
            false if k == 0.0 => {
                self.endless(i, end, u.way);
                return self.hidden(i, end, u);
            }
            false => Under { fade: k * u.fade, ..u },
            true => {
                self.look.fades.push((fade, clock, u.varies));
                let varies = self.look.fades.len() as u32 - 1;
                Under { varies, ..u }
            }
        };
        if how == How::Over && (u.full() || self.single(i, end)) {
            return self.steps(i, end, u);
        }
        let kind = match how {
            How::Blend(b) => paint::BLEND | (b as u32) << 8,
            _ => paint::FADE,
        };
        let u = self.within(kind, u);
        self.steps(i, end, u)
    }

    /// The steps from `i` to `end`, which don't show. (Of those that are parts
    /// of a limb with others elsewhere the light on these takes note: a figure
    /// holds each way its clothes can hang, and is lit as all of them.)
    fn hidden(&mut self, i: usize, end: usize, u: Under) -> Result<(), RenderError> {
        let first = self.c.limbs.partition_point(|(s, _)| (*s as usize) < i);
        let mut inside = self.c.limbs[first..].iter().take_while(|(s, _)| (*s as usize) < end);
        let others = |(_, l): &(u32, u32)| {
            let (a, b) = self.c.spans[*l as usize];
            (a as usize) < i || b as usize >= end
        };
        match u.light != UNLIT && inside.any(others) {
            true => self.steps(i, end, Under { gone: true, ..u }),
            false => Ok(()),
        }
    }

    /// Notes the ways to what has no bounds of its own in the steps from `i` to
    /// `end`, which don't show.
    fn endless(&mut self, mut i: usize, end: usize, way: u32) {
        while i < end {
            let next = self.c.endless.partition_point(|s| (s.0 as usize) < i);
            let Some(&(at, past)) = self.c.endless.get(next).filter(|s| (s.0 as usize) < end) else {
                return;
            };
            let at = at as usize;
            let (inside, clock, over) = match self.c.steps[i] {
                Step::Shape(_) | Step::Soft(_) | Step::Made(_) | Step::Picture(_) | Step::Pin(_) => {
                    if at == i {
                        let mut way = way;
                        for _ in 0..past {
                            while way != 0 && self.look.ways[way as usize].back != NONE {
                                way = self.look.ways[way as usize].parent;
                            }
                            way = self.look.ways[way as usize].parent;
                        }
                        self.look.endless.push(way);
                    }
                    i += 1;
                    continue;
                }
                Step::Move { clock, what, end } => (end, clock, Some(what)),
                Step::Layer { clock, end, .. } | Step::Blend { clock, end, .. } => (end, clock, None),
                Step::Fade { end, .. }
                | Step::Light { end, .. }
                | Step::Mask { end, .. }
                | Step::Change { end, .. }
                | Step::Both { end, .. } => (end, 0, None),
            };
            let inside = inside as usize;
            // (What moves none of them is not looked at.)
            if at < inside {
                match (self.on(clock), over) {
                    (Some(t), Some(what)) => {
                        let way = self.way(way, clock, what, t);
                        self.endless(i + 1, inside, way);
                    }
                    (None, None) => {}
                    _ => self.endless(i + 1, inside, way),
                }
            }
            i = inside;
        }
    }

    /// Whether the steps from `i` to `end` come to one layer.
    fn single(&self, mut i: usize, end: usize) -> bool {
        while i < end {
            match self.c.steps[i] {
                Step::Shape(_) | Step::Soft(_) | Step::Made(_) | Step::Picture(_) | Step::Pin(_) => {
                    return i + 1 == end;
                }
                Step::Fade { end: e, .. } | Step::Move { end: e, .. } | Step::Light { end: e, .. }
                    if e as usize == end =>
                {
                    i += 1;
                }
                _ => return false,
            }
        }
        true
    }

    /// Where something goes that is made of several layers and faded.
    fn fading(&mut self, u: Under) -> Under {
        match u.full() {
            true => u,
            false => self.within(paint::FADE, u),
        }
    }

    /// In a scope that shows as much as `u` says.
    fn within(&mut self, kind: u32, u: Under) -> Under {
        let now = self.look.fade(u.fade, u.varies, self.look.at[1]);
        let params = self.word(&[now]);
        let scope = self.scope(kind, u, params);
        if u.varies != NONE {
            self.look.scopes[scope as usize].varies = Varies::Fade(u.fade, u.varies);
        }
        Under {
            scope,
            fade: 1.0,
            varies: NONE,
            ..u
        }
    }

    /// In a scope in `u` with the params of `op` (on a clock, whose times are
    /// `t`).
    fn changing(&mut self, kind: u32, u: Under, (what, clock): (u32, u32), t: Three) -> Result<Under, RenderError> {
        let now = self.look.params(what, t[1])?;
        let params = self.word(&now);
        let scope = self.scope(kind, u, params);
        let op = &self.c.ops[what as usize];
        let mut each = u.each;
        // (What is cut by an edge that goes is blurred, whatever it is.)
        let crop = |v: &[f32]| -> [f64; 4] { std::array::from_fn(|k| v[k] as f64) };
        if op.def.name == "crop" && self.look.ways[u.way as usize].moves {
            let rect = [crop(&now); 3];
            each |= self.look.seen.blurs(self.look.crop_goes(u.way, &rect));
            self.look.crops.push((u.way, rect));
        }
        if op.changes && !same(&t) {
            let (a, b) = (self.look.params(what, t[0])?, self.look.params(what, t[2])?);
            let cuts = op.edges && (a != now || b != now);
            if cuts || (0..now.len()).any(|k| jumps(a[k], now[k], b[k])) || op.strays(t) {
                self.look.scopes[scope as usize].varies = Varies::Op(what, clock);
            }
            if cuts && op.def.name == "crop" {
                self.look.crops.push((u.way, [crop(&a), crop(&now), crop(&b)]));
            }
            each |= cuts;
        }
        Ok(Under { scope, each, ..u })
    }

    fn word(&mut self, v: &[f32]) -> (u32, u32) {
        let at = self.look.words.len() as u32;
        self.look.words.extend_from_slice(v);
        (at, v.len() as u32)
    }

    fn scope(&mut self, kind: u32, u: Under, params: (u32, u32)) -> u32 {
        let depth = self.look.scopes[u.scope as usize].depth + 1;
        self.look.scopes.push(Scope {
            kind,
            parent: u.scope,
            depth,
            params,
            way: u.way,
            varies: Varies::No,
            each: false,
        });
        self.look.scopes.len() as u32 - 1
    }

    /// Transform `what` on its own times `t`, under `parent`.
    fn way(&mut self, parent: u32, clock: u32, what: u32, t: Three) -> u32 {
        let m = self.look.moved_by(what);
        let changes = m.changes;
        let outer = self.look.ways[parent as usize];
        let own = match changes {
            false => [m.still; 3],
            true => at_each(t, |t| m.what.at(t)),
        };
        let at = match changes || outer.changes {
            false => [outer.at[1].mul(own[1]); 3],
            true => std::array::from_fn(|k| outer.at[k].mul(own[k])),
        };
        let moves = (changes || outer.changes) && self.look.drifts(&at);
        self.look.ways.push(Way {
            parent,
            what,
            clock,
            back: NONE,
            changes: changes || outer.changes,
            moves,
            at,
        });
        self.look.ways.len() as u32 - 1
    }

    fn thing(&mut self, what: Leaf, u: Under, goes: bool) -> &mut Thing {
        let fade = self.look.fade(u.fade, u.varies, self.look.at[1]);
        self.look.things.push(Thing {
            what,
            way: u.way,
            scope: u.scope,
            light: UNLIT,
            limb: NONE,
            fade,
            steady: u.fade,
            varies: u.varies,
            gone: u.gone,
            each: goes || u.each,
            cut_by: u.each,
            goes,
            spans: f64::INFINITY,
            flashes: false,
            morphs: false,
            outlines: NONE,
            at: [ops::Affine::IDENTITY; 3],
            keys: [0; 3],
            level: 0,
            view: None,
            cut: None,
            ends: None,
            far: None,
            soft: None,
        });
        self.look.things.last_mut().expect("just added")
    }

    fn shape(&mut self, k: u32, u: Under) -> Result<(), RenderError> {
        let s = &self.c.shapes[k as usize];
        let Some(t) = self.on(s.clock) else {
            return Ok(());
        };
        let on = self.goes(s, t, u);
        let gone = u.gone || s.clear(t, on.goes);
        if gone && (u.light == UNLIT || s.lit.as_ref().is_none_or(|l| l.limb.is_none())) {
            return Ok(());
        }
        let u = Under { gone, ..u };
        let (light, limb) = match s.lightable && u.light != UNLIT {
            false => (UNLIT, NONE),
            true => {
                let limb = match s.lit.as_ref().and_then(|l| l.limb) {
                    None => NONE,
                    Some(l) => {
                        let copy = self.met.entry((u.light, k)).or_default();
                        *copy += 1;
                        let id = (u.light, *copy, l);
                        let list = &mut self.look.limbs;
                        *self.limb_ids.entry(id).or_insert_with(|| {
                            list.push(id);
                            list.len() as u32 - 1
                        })
                    }
                };
                (u.light, limb)
            }
        };
        let thing = self.thing(Leaf::Shape(k), u, on.goes);
        (thing.light, thing.limb) = (light, limb);
        (thing.at, thing.keys, thing.morphs) = (on.at, on.keys, on.morphs);
        Ok(())
    }

    /// Where a shape is during the shutter.
    fn goes(&self, s: &Shape, t: Three, u: Under) -> On {
        let way = &self.look.ways[u.way as usize];
        let own = match (&s.still, &s.place) {
            (Some(m), _) => [*m; 3],
            (None, Some(p)) => at_each(t, |t| p.at(t)),
            (None, None) => [ops::Affine::IDENTITY; 3],
        };
        let other = |v: &dyn Fn(usize, usize) -> bool| s.moves && (v(0, 1) || v(1, 2));
        let key = |t: f64| geom::outline_key(&s.outline.node, t);
        let keys = match (s.outline.still, s.moves) {
            (true, _) => [0; 3],
            (_, true) => at_each(t, key),
            (_, false) => [key(t[1]); 3],
        };
        let morphs = other(&|a, b| keys[a] != keys[b]);
        let at = std::array::from_fn(|k| way.at[k].mul(own[k]));
        On {
            goes: morphs
                || match other(&|a, b| own[a] != own[b]) {
                    true => self.look.drifts(&at),
                    false => way.moves,
                },
            morphs,
            at,
            keys,
        }
    }

    /// A blurred shape.
    fn soft(&mut self, k: u32, u: Under) -> Result<(), RenderError> {
        let b = &self.c.softs[k as usize];
        let s = &self.c.shapes[b.shape as usize];
        if b.wide {
            self.look.endless.push(u.way);
        }
        // (While its blur is off, it is shown as it is.)
        if self.radius(b).is_none() {
            return self.shape(b.shape, u);
        }
        let Some(t) = self.on(s.clock) else {
            return Ok(());
        };
        let on = self.goes(s, t, u);
        if s.clear(t, on.goes) {
            return Ok(());
        }
        let thing = self.thing(Leaf::Soft(k), u, on.goes);
        (thing.at, thing.keys, thing.morphs) = (on.at, on.keys, on.morphs);
        Ok(())
    }

    /// How far a soft shape spreads, if it does.
    fn radius(&mut self, b: &Soft) -> Option<f64> {
        let t = self.on(b.clock)?;
        Some(b.radius.at(t[1])[0]).filter(|r| *r > 0.0)
    }

    fn pin(&mut self, k: u32, u: Under) {
        let p = &self.c.pins[k as usize];
        let moves = self.look.ways[u.way as usize].moves;
        // (It has no window: one that has is no part of a canvas.)
        let Some(t) = self.on(p.clock) else { return };
        let node = &self.c.ops[p.op as usize].node;
        let at = |t: f64| ops::pin(node, &self.look.fmt, t).map(|p| (p.quad, p.source));
        let own = p.moves && (at(t[0]) != at(t[1]) || at(t[1]) != at(t[2]));
        self.thing(Leaf::Pin(k), u, moves || own);
    }

    fn made(&mut self, k: u32, u: Under) -> Result<(), RenderError> {
        let m = &self.c.made[k as usize];
        let Some(t) = self.on(m.clock) else {
            return Ok(());
        };
        let op = &self.c.ops[m.op as usize];
        if m.kind != Some(SHAPE) {
            self.look.endless.push(u.way);
        }
        if m.kind.is_none() {
            // (Often nothing at all: where a figure holds what it was not given.)
            let mut v = Vec::with_capacity(op.def.params);
            ops::pack(op.def, &op.id, &op.node, &self.look.fmt, t[1], None, &mut v)?;
            if v[3] == 0.0 {
                return Ok(());
            }
        }
        let varies = |p: &Param| {
            p.is_animated() && {
                let v = p.eval_vals(t[1]);
                let same = |at: f64| v.as_deref() == p.eval_vals(at).as_deref();
                !same(t[0]) || !same(t[2])
            }
        };
        let own = m.moves && op.node.params.iter().any(|(k, p)| super::moves(op.def, k) && varies(p));
        // (One color all over is the same wherever it is put.)
        let goes = m.kind.is_some() && (own || self.look.ways[u.way as usize].moves);
        self.thing(Leaf::Made(k), u, goes).morphs = own;
        Ok(())
    }
}

/// Where what is in `r` at any time was, when these put it there.
pub(super) fn from_there(at: impl Iterator<Item = ops::Affine>, r: ops::Rect) -> ops::Rect {
    at.filter_map(|m| m.inverse())
        .fold(ops::EMPTY, |all, m| ops::union(all, on_frame(r, &m)))
}

/// Where thing `x` is at the shutter's start, its middle or end (`k`): outline
/// `c`, that goes `own` px itself.
fn boxed(x: &Thing, c: &Cut, own: f64, k: usize) -> ops::Rect {
    let at = &x.at[k];
    let soft = x.soft.map_or(0.0, |s| s.reach() * at.mul(s.back).stretch().0);
    let more = own * at.stretch().0 + soft;
    let b = cuts::bounds_of(c, at);
    [b[0] - more, b[1] - more, b[2] + more, b[3] + more]
}

/// Whether anything under `m` has a size.
fn shown(m: &ops::Affine) -> bool {
    let s = m.stretch().0;
    s > 1e-9 && s.is_finite()
}

/// How much longer lines get under `m`, at most: |dx| + |dy| after over
/// before.
fn grow(m: &ops::Affine) -> f64 {
    let [a, b, c, d, ..] = m.0;
    (a.abs() + b.abs()).max(c.abs() + d.abs())
}

/// `m` without its move.
fn unmoved(m: &ops::Affine) -> ops::Affine {
    let [a, b, c, d, ..] = m.0;
    ops::Affine([a, b, c, d, 0.0, 0.0])
}

/// How much `m` scales (the geometric mean of its stretches).
fn scale_of(m: &ops::Affine) -> f64 {
    m.det().abs().sqrt()
}

impl Shape {
    /// Whether its texture changes with time.
    fn retextured(&self) -> bool {
        let changes = |(k, p): (&String, &Param)| k.starts_with("texture") && p.is_animated();
        self.textured && self.node.as_ref().is_some_and(|n| n.params.iter().any(changes))
    }

    /// Whether its color or how much of it shows strays (see [`strays`]).
    fn strays(&self, t: Three) -> bool {
        let of = |n: &Node, k: &str| n.params.get(k).is_some_and(|p| strays(p, t));
        let any = |n: &Arc<Node>| of(n, "color") || of(n, "opacity");
        self.color.is_none() && self.node.as_ref().is_some_and(any)
    }

    /// Whether nothing of it shows at its own times `t`: at the frame's, and at
    /// the others too if it moves (see [`Look::color`]).
    fn clear(&self, t: Three, moves: bool) -> bool {
        match (self.color, &self.node) {
            (Some(c), _) => c[3] == 0.0,
            (None, Some(n)) => n.params.get("opacity").is_some_and(|p| {
                let never = || is_zero(p, t[0]) && is_zero(p, t[2]) && !strays(p, t);
                p.is_animated() && is_zero(p, t[1]) && (!moves || never())
            }),
            (None, None) => false,
        }
    }
}

impl Outline {
    /// Which of its outlines is cut at a level: a stroke's are as fine as they
    /// need to be, and change only every half octave.
    fn strike(&self, level: i32) -> i32 {
        match self.stroked {
            true => geom::strike_step(level),
            false => 0,
        }
    }

    /// Its line (of a stroke, what that goes along), if that is always the same and
    /// there is a lot of it.
    fn large(&self, fmt: &ultrafast_graph::Format, shape: &NodeId) -> Option<&geom::Large> {
        let find = || match &self.glyphs {
            Some(glyphs) => geom::Large::new(glyphs.clone()),
            None => geom::Large::of(shape, &self.node, fmt),
        };
        self.large.get_or_init(find).as_ref()
    }

    /// The lines of its outline `key` for a size, if they are kept.
    fn known(&self, key: u64, level: i32, view: Option<Patch>) -> Option<Arc<Cut>> {
        let mut kept = self.kept.lock().unwrap();
        let Kept { cuts, asked, .. } = &mut *kept;
        // (One without curves is the same at every level.)
        let (at, cut) = match cuts.get_mut(&(key, Sizes::One(level), view)) {
            None => cuts.get_mut(&(key, Sizes::Any(self.strike(level)), view))?,
            Some(made) => made,
        };
        *asked += 1;
        *at = *asked;
        Some(cut.clone())
    }

    /// The lines of its outline `key` (0: the only one), at its time `t`, for
    /// a size; with a `view` only as they are seen there.
    pub(super) fn cut(
        self: &Arc<Self>,
        key: u64,
        level: i32,
        t: f64,
        fmt: &ultrafast_graph::Format,
        shape: &NodeId,
        view: Option<Patch>,
    ) -> Result<Arc<Cut>, RenderError> {
        if let Some(c) = self.known(key, level, view) {
            return Ok(c);
        }
        let (cut, path) = match self.stroke([t], level, fmt, shape, view)? {
            Some([cut]) => (cut, None),
            None => {
                let path = self.path(key, level, t, fmt, shape)?;
                (self.lines(&path, level, shape, view)?, Some(path))
            }
        };
        let mut kept = self.kept.lock().unwrap();
        // (It is cut again only if it has curves.)
        let sizes = match cut.lines.straight {
            true => Sizes::Any(self.strike(level)),
            false => {
                let most = if self.still { 1 } else { PATHS };
                if let Some(path) = path {
                    kept.path((key, self.strike(level), path), most);
                }
                Sizes::One(level)
            }
        };
        // Of one, the sizes it was seen at last (by all who draw): in a crowd many
        // shapes have it, each at its own. Or its last outlines.
        kept.room(match self.still {
            true => (2 * Arc::strong_count(self)).max(24),
            false => 4,
        });
        kept.asked += 1;
        let cut = (kept.asked, cut);
        // (Another may have cut it meanwhile: then all draw with that one.)
        Ok(kept.cuts.entry((key, sizes, view)).or_insert(cut).1.clone())
    }

    /// The lines of a stroke that changes, at its times `t`: the same ones at
    /// each. None for any other outline, and where it isn't made of the same.
    fn stroke<const N: usize>(
        &self,
        t: [f64; N],
        level: i32,
        fmt: &ultrafast_graph::Format,
        shape: &NodeId,
        view: Option<Patch>,
    ) -> Result<Option<[Arc<Cut>; N]>, RenderError> {
        if self.still || !self.stroked {
            return Ok(None);
        }
        let line = self.large(fmt, shape).map(|l| &l.line);
        let seen = view.map(|v| v.rect());
        match geom::stroked(shape, &self.node, fmt, t, level, cuts::EXACT, line, seen) {
            Err(GeomError::Endless(_)) => Err(RenderError::Endless(shape.clone())),
            made => Ok(made?.map(|all| all.map(|l| Cut::new(l, false)))),
        }
    }

    /// Its outline `key`, at its time `t`, as a filled path for a size.
    fn path(
        &self,
        key: u64,
        level: i32,
        t: f64,
        fmt: &ultrafast_graph::Format,
        shape: &NodeId,
    ) -> Result<Arc<BezPath>, RenderError> {
        let strike = self.strike(level);
        let last = self.kept.lock().unwrap().path_of(key, strike);
        let path = match last.or_else(|| self.glyphs.clone()) {
            Some(p) => p,
            None => {
                let size = geom::strike_size(strike);
                let made = geom::filled_outline(shape, &self.node, fmt, t, size, self.hangs.as_ref());
                Arc::new(match made {
                    Err(GeomError::Endless(_)) => return Err(RenderError::Endless(shape.clone())),
                    made => made?,
                })
            }
        };
        // (Zoomed until its numbers are too large.)
        match level > geom::top_step(geom::reach(&path)) {
            true => Err(RenderError::Endless(shape.clone())),
            false => Ok(path),
        }
    }

    /// The lines of `path`, one of its outlines, for a size.
    fn lines(&self, path: &BezPath, level: i32, shape: &NodeId, view: Option<Patch>) -> Result<Arc<Cut>, RenderError> {
        let seen = view.map(|v| v.rect());
        let lines = geom::cut_for_view(path, cuts::level_scale(level), geom::MOST_EVER, cuts::EXACT, seen);
        match lines.lines.len() >= geom::MOST_EVER {
            true => Err(RenderError::Endless(shape.clone())),
            false => Ok(Cut::new(lines, self.still)),
        }
    }

    /// Its outlines `keys` at the shutter's start, its middle and end, its times
    /// `t`: of the same lines, if they can be. (See [`Outline::cut`].)
    pub(super) fn bent(
        self: &Arc<Self>,
        keys: [u64; 3],
        level: i32,
        t: Three,
        fmt: &ultrafast_graph::Format,
        shape: &NodeId,
        view: Option<Patch>,
    ) -> Result<Arc<Bent>, RenderError> {
        // (One without curves is the same at every level.)
        let is_for = |at: i32, b: &Bent| at == level || self.strike(at) == self.strike(level) && b.is_for(level);
        let known = |kept: &Kept| {
            let mut all = kept.bent.iter();
            let made = all.find(|((k, at, v), b)| *k == keys && *v == view && is_for(*at, b));
            made.map(|(_, b)| b.clone())
        };
        if let Some(b) = known(&self.kept.lock().unwrap()) {
            return Ok(b);
        }
        let mut paths = None;
        let alike = match self.stroke(t, level, fmt, shape, view)? {
            Some(cuts) => Some(cuts),
            None if self.stroked && t.iter().any(|t| geom::is_stroked(&self.node, *t)) => None,
            None => {
                let of = |k: usize| self.path(keys[k], level, t[k], fmt, shape);
                let [a, b, c] = paths.insert([of(0)?, of(1)?, of(2)?]);
                let lines = geom::cut_alike([a, b, c], cuts::level_scale(level), geom::MOST_EVER, cuts::EXACT);
                lines.map(|lines| lines.map(|l| Cut::new(l, false)))
            }
        };
        let goes = alike.as_ref().and_then(|[a, m, b]| cuts::goes(a, m, b));
        let bent = Arc::new(Bent {
            goes: goes.or_else(|| geom::outline_goes(shape, &self.node, fmt, t)),
            alike: goes.is_some(),
            cuts: match (alike, &paths) {
                (Some(cuts), _) => cuts,
                (None, Some(paths)) => {
                    let of = |k: usize| self.lines(&paths[k], level, shape, view);
                    [of(0)?, of(1)?, of(2)?]
                }
                (None, None) => {
                    let of = |k: usize| self.cut(keys[k], level, t[k], fmt, shape, view);
                    [of(0)?, of(1)?, of(2)?]
                }
            },
        });
        let mut kept = self.kept.lock().unwrap();
        // (What is still drawn with takes no more room for being kept.)
        let idle = |b: &Arc<Bent>| Arc::strong_count(b) == 1 && !b.cuts.iter().any(is_held);
        while kept.bent.len() >= 4
            && let Some(k) = kept.bent.iter().position(|(_, b)| idle(b))
        {
            kept.bent.remove(k);
        }
        kept.bent.push(((keys, level, view), bent.clone()));
        if let Some(paths) = paths
            && bent.cuts.iter().any(|c| !c.lines.straight)
        {
            let strike = self.strike(level);
            for (key, path) in keys.into_iter().zip(paths) {
                kept.path((key, strike, path), PATHS);
            }
        }
        Ok(bent)
    }
}

/// So many paths of an outline that changes are kept: those of a frame, for as
/// many as draw the film at a time.
const PATHS: usize = 3 * 8;

/// Whether a cut that is kept is drawn with, too.
fn is_held(cut: &Arc<Cut>) -> bool {
    Arc::strong_count(cut) > 1
}

impl Kept {
    /// Makes room for one more of its cuts where `most` are kept: lets go of those
    /// that nobody asked for the longest. (Not of what is still drawn with: that
    /// takes no more room for being kept.)
    fn room(&mut self, most: usize) {
        let over = (self.cuts.len() + 1).saturating_sub(most);
        if over == 0 {
            return;
        }
        let idle = self.cuts.iter().filter(|(_, (_, cut))| !is_held(cut));
        let mut idle: Vec<_> = idle.map(|(which, (at, _))| (*at, *which)).collect();
        idle.sort_unstable_by_key(|(at, _)| *at);
        // (Some more than that: looking for them takes a while where there are many.)
        for (_, which) in idle.into_iter().take(over + most / 8) {
            self.cuts.remove(&which);
        }
    }

    /// Its path `key`, for a half octave of sizes, if that is kept.
    fn path_of(&self, key: u64, strike: i32) -> Option<Arc<BezPath>> {
        let of = |p: &&(u64, i32, Arc<BezPath>)| (p.0, p.1) == (key, strike);
        self.paths.iter().rev().find(of).map(|p| p.2.clone())
    }

    /// Keeps a path, and `most` of them.
    fn path(&mut self, new: (u64, i32, Arc<BezPath>), most: usize) {
        if self.path_of(new.0, new.1).is_none() {
            let over = (self.paths.len() + 1).saturating_sub(most);
            self.paths.drain(..over);
            self.paths.push(new);
        }
    }
}

impl Bent {
    /// Whether its lines, which were cut for another size, are those of `level`
    /// too: it has no curves, and none are kept exactly that needn't be, or
    /// other than they should.
    fn is_for(&self, level: i32) -> bool {
        self.cuts.iter().all(|c| {
            let l = &c.lines;
            let far = (l.half[0] + l.half[1]) * 2.0 * cuts::level_scale(level) > cuts::EXACT;
            l.straight && level <= l.top && far != l.exact.is_empty()
        })
    }
}

/// An outline's lines: those it has all the time, or while it changes.
#[derive(Clone)]
enum Lines {
    One(Arc<Cut>),
    Bent(Arc<Bent>),
}

impl Look {
    /// The color a shape has itself at the instant `t`. (That is the frame's
    /// time for one that holds still, which so gives way to another between two
    /// frames; one that moves is painted as at each of its places.)
    fn color(&self, s: &Shape, t: f64) -> Result<[f32; 4], RenderError> {
        match (s.color, &s.node) {
            (Some(c), _) => Ok(c),
            (None, Some(node)) => painted(&s.id, node, &self.fmt, self.local(s.clock, t), s.tint),
            (None, None) => unreachable!("its color changes"),
        }
    }

    /// Whether the color a shape has itself jumps during the shutter.
    fn turns(&self, s: &Shape) -> Result<bool, RenderError> {
        if s.color.is_some() {
            return Ok(false);
        }
        let [a, m, b] = self.at.map(|t| self.color(s, t));
        let (a, m, b) = (a?, m?, b?);
        Ok((0..4).any(|k| jumps(a[k], m[k], b[k])) || self.strays(s))
    }

    /// Whether the color of `s`, or how much of it shows, strays.
    fn strays(&self, s: &Shape) -> bool {
        s.strays(self.at.map(|t| self.local(s.clock, t)))
    }

    /// Whether one of the fades `varies`, and those that is in, strays.
    fn fade_strays(&self, mut varies: u32) -> bool {
        while varies != NONE {
            let (fade, clock, next) = self.fades[varies as usize];
            if self.canvas.fades[fade as usize].strays(self.at.map(|t| self.local(clock, t))) {
                return true;
            }
            varies = next;
        }
        false
    }

    /// How much shows at the instant `t` of what shows `steady` of it and is
    /// faded by `varies` and those that is in.
    fn fade(&self, steady: f32, mut varies: u32, t: f64) -> f32 {
        let mut k = steady;
        while varies != NONE {
            let (fade, clock, next) = self.fades[varies as usize];
            k *= self.canvas.fades[fade as usize].at(self.local(clock, t));
            varies = next;
        }
        k
    }

    /// What the op `what` reads at its own time `t`.
    fn params(&self, what: u32, t: f64) -> Result<Vec<f32>, RenderError> {
        let op = &self.canvas.ops[what as usize];
        let mut v = Vec::with_capacity(op.def.params);
        ops::pack(op.def, &op.id, &op.node, &self.fmt, t, None, &mut v)?;
        Ok(v)
    }

    fn local(&self, clock: u32, t: f64) -> f64 {
        match clock {
            0 => t,
            c => on_clock(self.chain(c), t, self.at[1]).unwrap_or(t),
        }
    }

    /// The shape a thing is, blurred or not.
    fn outlined(&self, x: &Thing) -> Option<&Shape> {
        let k = match x.what {
            Leaf::Shape(k) => k,
            Leaf::Soft(k) => self.canvas.softs[k as usize].shape,
            _ => return None,
        };
        Some(&self.canvas.shapes[k as usize])
    }

    /// Where shape `s` is under `outer` at the instant `t`.
    fn put(&self, s: &Shape, outer: &ops::Affine, t: f64) -> ops::Affine {
        match (&s.still, &s.place) {
            (Some(m), _) => outer.mul(*m),
            (None, Some(p)) => outer.mul(p.at(self.local(s.clock, t))),
            (None, None) => *outer,
        }
    }

    /// Which lines a thing is drawn with (those of a size), and how it is
    /// blurred if that is seen; none when it has no size.
    fn sized(&self, x: &Thing) -> Result<Option<(i32, Option<Softly>)>, RenderError> {
        let Some(s) = self.outlined(x) else {
            return Ok(Some((0, None)));
        };
        // How much it is stretched on the frame at most, from where `back`
        // leads from.
        let stretch = |back: ops::Affine| {
            let of = |k: usize| x.at[k].mul(back).stretch().0;
            match x.each {
                true => (0..3).map(of).fold(0.0, f64::max),
                false => of(1),
            }
        };
        if let Leaf::Soft(k) = x.what {
            let b = &self.canvas.softs[k as usize];
            // (Its picture is turned as the shape itself is, not as what it is
            // under.)
            let turn = match b.own {
                true => ops::Affine::IDENTITY,
                false => unmoved(&self.put(s, &ops::Affine::IDENTITY, self.at[1])),
            };
            let radius = b.radius.at(self.local(b.clock, self.at[1]))[0];
            if let Some(back) = turn.inverse()
                && let Some((density, sigma)) = density(radius, stretch(back))
            {
                let on = Softly {
                    turn,
                    back,
                    density,
                    sigma,
                };
                return Ok(Some((cuts::level(on.onto().stretch().0), Some(on))));
            }
        }
        match stretch(ops::Affine::IDENTITY) {
            f64::INFINITY => Err(RenderError::Endless(s.id.clone())),
            most => Ok((most > 1e-9 && most.is_finite()).then(|| (cuts::level(most), None))),
        }
    }

    /// Cuts the outlines of what shows, and lets go of what has no size.
    fn cut(&mut self) -> Result<(), RenderError> {
        let canvas = self.canvas.clone();
        let sizes: Vec<_> = self.things.iter().map(|x| self.sized(x)).collect::<Result<_, _>>()?;
        let mut sizes = sizes.into_iter();
        self.things.retain_mut(|x| match sizes.next().flatten() {
            None => false,
            Some((level, soft)) => {
                (x.level, x.soft) = (level, soft);
                if let (Leaf::Soft(k), None) = (x.what, soft) {
                    x.what = Leaf::Shape(canvas.softs[k as usize].shape);
                }
                true
            }
        });
        for k in 0..self.things.len() {
            self.things[k].view = self.view(&self.things[k]);
        }
        let look = &*self;
        // Their lines, and those that are not made yet, each once: what is one
        // of them, and all that are it.
        let mut cuts: Vec<Option<Lines>> = vec![None; look.things.len()];
        let mut new: Vec<usize> = Vec::new();
        let mut same: HashMap<(*const Outline, [u64; 3], i32, Option<Patch>), usize> = HashMap::new();
        let mut wait: Vec<(usize, usize)> = Vec::new();
        for (i, x) in look.things.iter().enumerate() {
            let Some(s) = look.outlined(x) else { continue };
            if !x.morphs {
                cuts[i] = s.outline.known(x.keys[1], x.level, x.view).map(Lines::One);
            }
            if cuts[i].is_none() {
                let which = same
                    .entry((Arc::as_ptr(&s.outline), x.keys, x.level, x.view))
                    .or_insert_with(|| {
                        new.push(i);
                        new.len() - 1
                    });
                wait.push((i, *which));
            }
        }
        let made = helpers::each_outline(new.len(), |n| -> Result<Lines, RenderError> {
            ultrafast_gpu::may_go_on()?;
            look.lines(&look.things[new[n]])
        });
        let made: Vec<Lines> = made.into_iter().collect::<Result<_, _>>()?;
        for (i, n) in wait {
            cuts[i] = Some(made[n].clone());
        }
        let nothing = |c: &Option<Arc<Cut>>| c.as_ref().is_some_and(|c| c.lines.lines.is_empty());
        for (x, lines) in self.things.iter_mut().zip(cuts) {
            if let Some(lines) = lines {
                x.take(lines);
            }
        }
        self.things.retain(|x| !nothing(&x.cut));
        Ok(())
    }

    /// The lines of a thing's outline.
    fn lines(&self, x: &Thing) -> Result<Lines, RenderError> {
        let s = self.outlined(x).expect("an outline");
        let t = self.at.map(|t| self.local(s.clock, t));
        Ok(match x.morphs {
            true => Lines::Bent(s.outline.bent(x.keys, x.level, t, &self.fmt, &s.id, x.view)?),
            false => Lines::One(s.outline.cut(x.keys[1], x.level, t[1], &self.fmt, &s.id, x.view)?),
        })
    }

    /// The part of its outline's space that is seen of a thing while the shutter is
    /// open, and a little more, when there is a lot of it and most is elsewhere: then
    /// it is cut only there.
    fn view(&self, x: &Thing) -> Option<Patch> {
        /// How much of it (its box) is seen of one that is cut whole.
        const MOST: f64 = 0.7;
        let Leaf::Shape(k) = x.what else { return None };
        let s = &self.canvas.shapes[k as usize];
        let all = s.outline.large(&self.fmt, &s.id)?.all;
        // (A picture that is kept is read elsewhere at another frame. How a limb is
        // lit depends on all of it, and how wide the light on a shape is that
        // doesn't say.)
        let says = |o: &Own| o.widths.iter().any(Option::is_some);
        let whole = x.light != UNLIT && !s.lit.as_deref().is_some_and(says);
        if whole || x.limb != NONE || self.seen.drawn != self.seen.on {
            return None;
        }
        let [x0, y0, x1, y1] = self.seen.on;
        let on = |k: usize| {
            let far = 1.25 * self.light_width(x, s, &x.at[k], self.at[k]) + cuts::MARGIN;
            self.seen_from(&x.at[k], [far + 0.02 * (x1 - x0), far + 0.02 * (y1 - y0)])
        };
        let [a, m, b] = [on(0)?, on(1)?, on(2)?];
        let mut all_of = ops::union(ops::union(a, m), b);
        // (Between these it may go a little farther.)
        for k in 0..4 {
            let far = (a[k] - m[k]).abs().max((b[k] - m[k]).abs()) / 2.0;
            all_of[k] += if k < 2 { -far } else { far };
        }
        let view = Patch::of(all_of)?;
        let r = view.rect();
        let part = |from: f64, to: f64, a: f64, b: f64| match to > from {
            true => (to.min(b) - from.max(a)).max(0.0) / (to - from),
            false => 1.0,
        };
        let seen = part(all.x0, all.x1, r.x0, r.x1) * part(all.y0, all.y1, r.y0, r.y1);
        (seen < MOST).then_some(view)
    }

    /// Where what is seen, and `more` (texels) around that, is in the space that
    /// `at` puts on the frame; none when it has no size there.
    fn seen_from(&self, at: &ops::Affine, more: [f64; 2]) -> Option<ops::Rect> {
        let ([x0, y0, x1, y1], [x, y]) = (self.seen.on, more);
        Some(on_frame([x0 - x, y0 - y, x1 + x, y1 + y], &at.inverse()?))
    }

    /// Whether all is cut that is seen of a thing, shape `s`, where `at` puts it at
    /// the instants `when`.
    fn is_cut(&self, x: &Thing, s: &Shape, at: &[ops::Affine], when: &[f64]) -> bool {
        let Some(view) = &x.view else { return true };
        at.iter().enumerate().all(|(k, m)| {
            let far = self.light_width(x, s, m, if x.each { when[k] } else { self.at[1] }) + 2.0;
            self.seen_from(m, [far; 2]).is_none_or(|b| view.holds(b))
        })
    }

    /// A thing of which all is cut.
    fn whole(&self, x: &Thing) -> Result<Thing, RenderError> {
        let mut all = Thing {
            view: None,
            ends: None,
            ..x.clone()
        };
        all.take(self.lines(&all)?);
        Ok(all)
    }

    /// Lets go of what doesn't show where nothing of its limb does.
    fn forget_gone(&mut self) {
        let mut shows = vec![false; self.limbs.len()];
        for x in self.things.iter().filter(|x| !x.gone && x.limb != NONE) {
            shows[x.limb as usize] = true;
        }
        self.things.retain(|x| !x.gone || shows[x.limb as usize]);
    }

    /// Lets go of what shows at no time and isn't blurred, and finds the scopes
    /// that hold something that is.
    fn settle(&mut self) -> Result<(), RenderError> {
        // (What fades within the shutter may show for some of it.)
        let faded = |x: &Thing| match x.varies {
            NONE => [x.fade; 3],
            v => self.at.map(|t| self.fade(x.steady, v, t)),
        };
        let keep: Vec<bool> = self
            .things
            .iter()
            .map(|x| x.gone || x.each || faded(x) != [0.0; 3] || self.fade_strays(x.varies))
            .collect();
        // The scopes that leap, or are in one that does.
        let mut leap = vec![false; self.scopes.len()];
        for (k, s) in self.scopes.iter().enumerate().skip(1) {
            leap[k] = leap[s.parent as usize]
                || match s.varies {
                    Varies::No => false,
                    Varies::Fade(steady, list) => {
                        leaps(self.at.map(|t| self.fade(steady, list, t))) || self.fade_strays(list)
                    }
                    Varies::Op(what, clock) => self.op_turns(what, clock)?,
                };
        }
        let mut flash = Vec::with_capacity(self.things.len());
        for x in &self.things {
            flash.push(!x.gone && (leap[x.scope as usize] || leaps(faded(x)) || self.fade_strays(x.varies)));
        }
        for (x, f) in self.things.iter_mut().zip(flash) {
            x.flashes = f;
        }
        let mut keep = keep.into_iter();
        self.things.retain(|_| keep.next() == Some(true));
        self.hold_each();
        Ok(())
    }

    /// Finds the scopes that hold something that is drawn at every sample.
    fn hold_each(&mut self) {
        self.scopes.iter_mut().for_each(|s| s.each = false);
        for x in self.things.iter().filter(|x| (x.each || x.flashes) && !x.gone) {
            let mut s = x.scope;
            while !std::mem::replace(&mut self.scopes[s as usize].each, true) && s != 0 {
                s = self.scopes[s as usize].parent;
            }
        }
    }

    /// Whether something the op `what` reads leaps during the shutter.
    fn op_turns(&self, what: u32, clock: u32) -> Result<bool, RenderError> {
        let [a, m, b] = self.at.map(|t| self.params(what, self.local(clock, t)));
        let (a, m, b) = (a?, m?, b?);
        let strays = self.canvas.ops[what as usize].strays(self.at.map(|t| self.local(clock, t)));
        Ok(strays || (0..m.len()).any(|k| turns_at([a[k], m[k], b[k]])))
    }

    /// Lets go of what is nowhere to be seen while the shutter is open: a
    /// figure that walks beside the frame.
    fn only_seen(&mut self) {
        let mut seen: Vec<bool> = self.things.iter().map(|x| self.is_seen(x)).collect();
        // (Where the light of one part of a limb falls depends on all of it.)
        let mut limbs = vec![false; self.limbs.len()];
        for (x, seen) in self.things.iter().zip(&seen).filter(|(x, _)| x.limb != NONE) {
            limbs[x.limb as usize] |= seen;
        }
        for (x, seen) in self.things.iter().zip(&mut seen).filter(|(x, _)| x.limb != NONE) {
            *seen = limbs[x.limb as usize];
        }
        let mut seen = seen.into_iter();
        self.things.retain(|_| seen.next() == Some(true));
    }

    /// Whether any of a thing may be seen while the shutter is open.
    fn is_seen(&self, x: &Thing) -> bool {
        let Some(b) = self.boxes(x) else { return true };
        let all = b.into_iter().fold(cuts::NOWHERE, ops::union);
        // (What is blurred fades out in up to three texels of its own picture
        // more, twice as large ones where that is drawn coarser.)
        let texel = |s: Softly| x.at.iter().map(|m| m.mul(s.back).stretch().0).fold(0.0, f64::max) / s.density;
        let rim = x.soft.map_or(0.0, |s| 6.0 * texel(s));
        // (Smooth as it goes, it may be a little out of the way between these.)
        let bend = |k: usize| 0.25 * ((all[k + 2] - all[k]) - (b[1][k + 2] - b[1][k])).max(0.0);
        self.seen.draws(all, [0, 1].map(|k| 2.0 + rim + bend(k)))
    }

    /// Where a thing is at the shutter's start, its middle and end; none when
    /// it has no bounds, or they are not known.
    fn boxes(&self, x: &Thing) -> Option<[ops::Rect; 3]> {
        let way = &self.ways[x.way as usize].at;
        Some(match (x.what, &x.cut) {
            (Leaf::Shape(_) | Leaf::Soft(_), Some(c)) => {
                let own = if x.morphs { x.far?[0] } else { 0.0 };
                match same(&x.at) {
                    true => [boxed(x, c, own, 1); 3],
                    false => [0, 1, 2].map(|k| boxed(x, c, own, k)),
                }
            }
            (Leaf::Pin(k), _) => {
                let p = &self.canvas.pins[k as usize];
                let node = &self.canvas.ops[p.op as usize].node;
                let quad = |k: usize| {
                    let q = ops::pin(node, &self.fmt, self.local(p.clock, self.at[k]))?.quad;
                    let q = q.map(|q| way[k].apply(q[0], q[1]));
                    Some(q.iter().fold(cuts::NOWHERE, |r, &(x, y)| ops::union(r, [x, y, x, y])))
                };
                [quad(0)?, quad(1)?, quad(2)?]
            }
            (Leaf::Made(k), _) => {
                let m = &self.canvas.made[k as usize];
                let op = &self.canvas.ops[m.op as usize];
                if m.kind != Some(SHAPE) {
                    return None;
                }
                std::array::from_fn(|k| {
                    let t = self.local(m.clock, self.at[k]);
                    on_frame(ops::bounds(op.def, &op.node, &self.fmt, t, &[], None), &way[k])
                })
            }
            _ => return None,
        })
    }

    /// Finds how far each thing goes, and lets what goes nowhere to be seen hold
    /// still, as it is at the frame's time: a camera creeps through most of a
    /// film.
    fn rest(&mut self) {
        let all = self.seen.on;
        for k in 0..self.things.len() {
            let x = &self.things[k];
            if !x.goes {
                self.things[k].spans = 0.0;
                continue;
            }
            let way = &self.ways[x.way as usize].at;
            let far = match (x.what, &x.cut) {
                (Leaf::Shape(k), Some(c)) if self.all_over(x, &self.canvas.shapes[k as usize], c) => 0.0,
                (Leaf::Shape(_) | Leaf::Soft(_), Some(c)) => {
                    let own = match (x.morphs, x.far) {
                        (false, _) => 0.0,
                        (true, Some([far, _])) => far * x.at[1].stretch().0,
                        (true, None) => continue,
                    };
                    let more = x.soft.map_or(0.0, |s| s.reach() * x.at[1].mul(s.back).stretch().0);
                    let b = cuts::bounds_of(c, &x.at[1]);
                    own + self.wanders(&x.at, [b[0] - more, b[1] - more, b[2] + more, b[3] + more])
                }
                (Leaf::Pin(k), _) => {
                    let p = &self.canvas.pins[k as usize];
                    let node = &self.canvas.ops[p.op as usize].node;
                    let on = |k: usize| {
                        let pin = ops::pin(node, &self.fmt, self.local(p.clock, self.at[k]))?;
                        Some((pin.quad.map(|q| way[k].apply(q[0], q[1])), pin))
                    };
                    let (Some(a), Some(m), Some(b)) = (on(0), on(1), on(2)) else {
                        continue;
                    };
                    if a.1.source != m.1.source || b.1.source != m.1.source {
                        continue;
                    }
                    let far = |p: &[(f64, f64); 4], q: &[(f64, f64); 4]| {
                        (0..4)
                            .map(|i| (p[i].0 - q[i].0).hypot(p[i].1 - q[i].1))
                            .fold(0.0, f64::max)
                    };
                    let far = far(&a.0, &b.0).max(far(&a.0, &m.0)).max(far(&m.0, &b.0));
                    if self.seen.blurs(far) && self.skips(&m.1, &way[1]) {
                        continue;
                    }
                    far
                }
                (Leaf::Made(k), _) if !x.morphs => {
                    let m = &self.canvas.made[k as usize];
                    let op = &self.canvas.ops[m.op as usize];
                    let b = match m.kind == Some(SHAPE) {
                        true => {
                            let t = self.local(m.clock, self.at[1]);
                            on_frame(ops::bounds(op.def, &op.node, &self.fmt, t, &[], None), &way[1])
                        }
                        false => all,
                    };
                    self.wanders(way, b)
                }
                _ => continue,
            };
            let x = &mut self.things[k];
            x.spans = self.seen.spans(far);
            // (What an edge that goes cuts is drawn with that.)
            if x.spans < 1.0 && !x.cut_by {
                (x.goes, x.each, x.morphs, x.ends) = (false, false, false, None);
            }
        }
    }

    /// Whether thing `x`, shape `s`, is one color all over what is seen while the
    /// shutter is open: a sky, a wall, a tint. It looks the same wherever it goes.
    fn all_over(&self, x: &Thing, s: &Shape, c: &Cut) -> bool {
        const MOST: usize = 256;
        let lines = &c.lines;
        if s.textured || x.light != UNLIT || x.morphs || lines.lines.len() > MOST || !lines.exact.is_empty() {
            return false;
        }
        // (An edge is drawn on the texels it touches.)
        let [x0, y0, x1, y1] = self.seen.on;
        let all = [x0 - 1.0, y0 - 1.0, x1 + 1.0, y1 + 1.0];
        let holds = |b: [f64; 4]| b[0] <= all[0] && b[1] <= all[1] && b[2] >= all[2] && b[3] >= all[3];
        if !x.at.iter().all(|m| holds(cuts::bounds_of(c, m))) {
            return false;
        }
        let ([mx, my], mid) = (lines.middle, ((x0 + x1) / 2.0, (y0 + y1) / 2.0));
        let mut winds = 0;
        for l in &lines.lines {
            let [ax, ay, bx, by] = l.map(f64::from);
            let ends = x.at.map(|m| [m.apply(mx + ax, my + ay), m.apply(mx + bx, my + by)]);
            // (Where it is between these it is in what holds them and where the
            // curve through them bends to.)
            let mut b = ops::EMPTY;
            for k in 0..2 {
                let [p, m, q] = [0, 1, 2].map(|t| ends[t][k]);
                let bend = (2.0 * m.0 - (p.0 + q.0) / 2.0, 2.0 * m.1 - (p.1 + q.1) / 2.0);
                b = [p, m, q, bend].iter().fold(b, |b, &(x, y)| ops::union(b, [x, y, x, y]));
            }
            if b[0] < all[2] && b[2] > all[0] && b[1] < all[3] && b[3] > all[1] {
                return false;
            }
            let [p, q] = ends[1];
            if (p.1 <= mid.1) != (q.1 <= mid.1) && p.0 + (mid.1 - p.1) / (q.1 - p.1) * (q.0 - p.0) > mid.0 {
                winds += if q.1 > p.1 { 1 } else { -1 };
            }
        }
        if s.even_odd { winds % 2 != 0 } else { winds != 0 }
    }

    /// Whether thing `x` is a picture that is read here and there only: each
    /// sample reads other texels of it, and what they show together no single
    /// one does.
    fn sparse(&self, x: &Thing) -> bool {
        let Leaf::Pin(k) = x.what else { return false };
        let p = &self.canvas.pins[k as usize];
        let pin = ops::pin(
            &self.canvas.ops[p.op as usize].node,
            &self.fmt,
            self.local(p.clock, self.at[1]),
        );
        pin.is_some_and(|pin| self.skips(&pin, &self.ways[x.way as usize].at[1]))
    }

    /// Whether `pin`, where `way` puts it, leaves out texels of its picture.
    fn skips(&self, pin: &ops::Pin, way: &ops::Affine) -> bool {
        const STEP: f64 = 1.0 / 64.0;
        let Some(back) = way.inverse() else { return true };
        let texels = self.ways[0].at[1].stretch().0 / STEP;
        let h = &pin.back;
        let on = |x: f64, y: f64| {
            let (x, y) = back.apply(x, y);
            let w = (h[6] * x + h[7] * y + h[8]) / texels;
            ((h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w)
        };
        let at = |q: [f64; 2]| {
            let (x, y) = way.apply(q[0], q[1]);
            let (o, u, v) = (on(x, y), on(x + STEP, y), on(x, y + STEP));
            ops::Affine([u.0 - o.0, u.1 - o.1, v.0 - o.0, v.1 - o.1, 0.0, 0.0])
                .stretch()
                .0
        };
        pin.quad.map(at).into_iter().any(|of| of > SKIPS)
    }

    /// Whether what `at` puts somewhere may be seen to go during the shutter,
    /// wherever on the frame it is.
    fn drifts(&self, at: &[ops::Affine; 3]) -> bool {
        if same(at) {
            return false;
        }
        // (What can't be measured, at zero scale, moves if it changes.)
        let known = at[0].inverse().is_some() && at[1].inverse().is_some();
        !known || self.seen.blurs(self.goes(at, self.seen.on))
    }

    /// How far (texels) something goes during the shutter, like [`Look::goes`],
    /// but wherever it is when the frame shows none of it.
    fn wanders(&self, at: &[ops::Affine; 3], b: [f64; 4]) -> f64 {
        match self.seen.part(b) {
            Some(_) if at[0].inverse().is_some() => self.goes(at, b),
            _ => f64::INFINITY,
        }
    }

    /// How many times a thing is drawn for `samples` samples, each for those
    /// that follow one another ([`paint::stops`]): it goes so little from one
    /// to the next that nobody could tell. (No fewer than the document asks
    /// for.) What changes otherwise is drawn for every one.
    fn stops(&self, x: &Thing, samples: usize) -> Result<usize, RenderError> {
        if !x.each && !x.flashes {
            return Ok(1);
        }
        let changes = x.varies != NONE
            || match (x.what, self.outlined(x)) {
                (Leaf::Made(k), _) => {
                    let m = &self.canvas.made[k as usize];
                    let at = |t: f64| self.params(m.op, self.local(m.clock, t));
                    let op = &self.canvas.ops[m.op as usize];
                    let now = at(self.at[1])?;
                    x.morphs || x.goes && op.changes && (at(self.at[0])? != now || at(self.at[2])? != now)
                }
                (_, Some(s)) => x.goes && (s.retextured() || self.turns(s)?),
                _ => false,
            };
        // (A picture that is drawn a few times has as many at each.)
        let pieces = self
            .shows(x)
            .and_then(|k| self.carried.get(&k))
            .map_or(1, Carry::pieces);
        Ok(match changes {
            true => samples,
            false => paint::stops_in(x.spans.max(self.seen.fewest as f64), samples, pieces),
        })
    }

    /// The same of a scope whose params or whose place are another at some.
    fn scope_stops(&self, s: &Scope, samples: usize) -> usize {
        let way = &self.ways[s.way as usize];
        match s.varies {
            _ if !s.each => 1,
            Varies::No if s.crops() && way.moves => {
                let rect = std::array::from_fn(|k| self.words[s.params.0 as usize + k] as f64);
                self.seen
                    .stops(self.seen.spans(self.crop_goes(s.way, &[rect; 3])), samples)
            }
            Varies::No => 1,
            _ => samples,
        }
    }

    /// How far (texels) the edges of a crop go that are `rect` (x, y, how wide,
    /// how high) at the shutter's start, middle and end.
    fn crop_goes(&self, way: u32, rect: &[[f64; 4]; 3]) -> f64 {
        // (As a square goes that is stretched to be all it shows.)
        let of = |k: usize| {
            let [x, y, w, h] = rect[k];
            self.ways[way as usize].at[k].mul(ops::Affine([w, 0.0, 0.0, h, x, y]))
        };
        let at = [of(0), of(1), of(2)];
        self.goes(&at, on_frame([0.0, 0.0, 1.0, 1.0], &at[1]))
    }

    /// Where one part of a limb moves, the light on all of it does.
    fn join_limbs(&mut self) {
        let mut moves = vec![false; self.limbs.len()];
        for x in self.things.iter().filter(|x| x.limb != NONE) {
            moves[x.limb as usize] |= x.each;
        }
        for x in self.things.iter_mut().filter(|x| x.limb != NONE) {
            x.each |= moves[x.limb as usize];
        }
    }

    /// Finds how far the fastest of what shows moves (texels), where the frame
    /// shows it.
    fn measure(&mut self) {
        let mut most = 0.0f64;
        let all = self.seen.on;
        for x in self.shown().filter(|x| x.each) {
            let way = &self.ways[x.way as usize];
            match (x.what, self.outlined(x)) {
                (Leaf::Picture(_), _) => continue,
                (Leaf::Pin(k), _) => {
                    let p = &self.canvas.pins[k as usize];
                    let node = &self.canvas.ops[p.op as usize].node;
                    let quad = |k: usize| ops::pin(node, &self.fmt, self.local(p.clock, self.at[k])).map(|p| p.quad);
                    let Some(mid) = quad(1) else { continue };
                    let on = |q: [f64; 2]| way.at[1].apply(q[0], q[1]);
                    let b = mid
                        .map(on)
                        .iter()
                        .fold(cuts::NOWHERE, |r, &(x, y)| ops::union(r, [x, y, x, y]));
                    if self.seen.part(b).is_none() {
                        continue;
                    }
                    let own = match p.moves {
                        false => 0.0,
                        true => [(0, 2), (0, 1), (1, 2)].into_iter().fold(0.0, |m: f64, (a, b)| {
                            let Some((a, b)) = quad(a).zip(quad(b)) else { return m };
                            (0..4).fold(m, |m, i| m.max((b[i][0] - a[i][0]).hypot(b[i][1] - a[i][1])))
                        }),
                    };
                    most = most.max(own * way.at[1].stretch().0 + self.goes(&way.at, b));
                }
                (_, Some(s)) => {
                    let at = x.at;
                    let more = x.soft.map_or(0.0, |s| s.reach() * at[1].mul(s.back).stretch().0);
                    let grown = |b: [f64; 4]| [b[0] - more, b[1] - more, b[2] + more, b[3] + more];
                    let c = x.cut.as_ref().expect("cut");
                    // (Nothing in the larger box goes farther than its corners.)
                    if self.goes(&at, grown(cuts::bounds_of(c, &at[1]))) > most {
                        most = most.max(self.goes(&at, grown(cuts::tight(c, &at[1]))));
                    }
                    if self.alone(x) {
                        most = most.max(self.goes_itself(s, c, &way.at[1]));
                    }
                }
                (Leaf::Made(k), _) => {
                    let m = &self.canvas.made[k as usize];
                    let op = &self.canvas.ops[m.op as usize];
                    if m.kind != Some(SHAPE) {
                        most = most.max(self.goes(&way.at, all));
                        continue;
                    }
                    let t = self.at.map(|t| self.local(m.clock, t));
                    let b = on_frame(ops::bounds(op.def, &op.node, &self.fmt, t[1], &[], None), &way.at[1]);
                    let far = |a: usize, b: usize| ops::shape_motion_px(&op.node, &self.fmt, t[a], t[b]);
                    let own = match m.moves && self.seen.part(b).is_some() {
                        true => far(0, 2).max(far(0, 1)).max(far(1, 2)) * way.at[1].stretch().0,
                        false => 0.0,
                    };
                    most = most.max(own + self.goes(&way.at, b));
                }
                _ => unreachable!("an outline"),
            }
        }
        for (way, r) in &self.crops {
            most = most.max(self.crop_goes(*way, r));
        }
        self.travel = most.max(self.unbounded());
    }

    /// Finds the blurred shapes the shutter blurs no more to be seen, which
    /// are drawn as they are at the frame's time, how often the others are, and
    /// those whose outline changes so slowly that even fewer of them do.
    fn calm(&mut self) -> Result<(), RenderError> {
        for k in 0..self.things.len() {
            let x = &self.things[k];
            let (Some(on), true, false) = (x.soft, x.each, x.gone) else {
                continue;
            };
            let s = self.outlined(x).expect("an outline");
            // How far its outline goes, in its own px.
            let own = if x.morphs { x.far } else { Some([0.0; 2]) };
            let Some([far, off]) = own else { continue };
            // (In `m` parts of the shutter, it goes an m-th of that in each.)
            let there = on.turn.stretch().0;
            let fits = |m: u32| {
                let m = m as f64;
                far * there <= m * CALM * on.sigma && off * there <= m * m * STEADY * on.sigma
            };
            let outlines = [1, 2, 4].into_iter().find(|m| fits(*m)).unwrap_or(NONE);
            // All of it, on the frame.
            let at = x.at;
            let (most, least) = at[1].mul(on.back).stretch();
            let more = on.reach() * most;
            let b = cuts::bounds_of(x.cut.as_ref().expect("cut"), &at[1]);
            let b = [b[0] - more, b[1] - more, b[2] + more, b[3] + more];
            let (spread, out) = (on.sigma * least, at[1].stretch().0);
            let holds = |i: u32| {
                // (A crop is as sharp as it is anywhere.)
                let s = &self.scopes[i as usize];
                s.varies == Varies::No && !(s.crops() && self.ways[s.way as usize].moves)
            };
            let mut scope = x.scope;
            while scope != 0 && holds(scope) {
                scope = self.scopes[scope as usize].parent;
            }
            let bent = (self.bends(&at, b, 0.0) + off * out) / (STEADY * spread);
            let calm = outlines == 1
                && scope == 0
                && x.varies == NONE
                && self.goes(&at, b) + far * out <= CALM * spread
                && bent <= 1.0
                && !(x.goes && self.turns(s)?);
            // (In `m` parts of the shutter, the same goes for each.)
            let spans = ((self.wanders(&at, b) + far * out) / (CALM * spread)).max(bent.sqrt());
            let x = &mut self.things[k];
            x.spans = x.spans.min(spans);
            x.outlines = outlines;
            x.morphs &= outlines != 1;
            x.ends = x.ends.take().filter(|_| x.morphs);
            x.each &= !calm;
        }
        Ok(())
    }

    /// How far (texels) something in `b` is at the frame's time from halfway
    /// between where `at` puts it at the shutter's start and end, at most, where
    /// the frame shows it, or no farther than `more` out of that.
    fn bends(&self, at: &[ops::Affine; 3], b: [f64; 4], more: f64) -> f64 {
        let Some(back) = at[1].inverse() else { return f64::MAX };
        let Some(b) = self.seen.near(b, [more; 2]) else {
            return 0.0;
        };
        let (from, to) = (at[0].mul(back), at[2].mul(back));
        [(b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3])]
            .into_iter()
            .fold(0.0, |far: f64, (x, y)| {
                let (p, q) = (from.apply(x, y), to.apply(x, y));
                far.max(((p.0 + q.0) / 2.0 - x).hypot((p.1 + q.1) / 2.0 - y))
            })
    }

    /// Whether a shape is moved apart from the transforms it is under, when it
    /// is not on a canvas: one that is blurred, or that several layers show.
    fn alone(&self, x: &Thing) -> bool {
        match x.what {
            Leaf::Soft(k) => self.canvas.softs[k as usize].wide,
            Leaf::Shape(k) => self.canvas.shapes[k as usize].often,
            _ => false,
        }
    }

    /// How far (texels) a shape's own move goes, where the frame shows it;
    /// `way`: where that puts it.
    fn goes_itself(&self, s: &Shape, c: &Cut, way: &ops::Affine) -> f64 {
        if !s.moves {
            return 0.0;
        }
        let own = self.at.map(|t| self.put(s, &ops::Affine::IDENTITY, t));
        let Some(back) = way.inverse() else { return 0.0 };
        let f = on_frame(self.seen.on, &back);
        let b = cuts::tight(c, &own[1]);
        let b = [b[0].max(f[0]), b[1].max(f[1]), b[2].min(f[2]), b[3].min(f[3])];
        if !(b[0] < b[2] && b[1] < b[3]) {
            return 0.0;
        }
        let mut far = 0.0f64;
        for (from, to) in [(0, 2), (0, 1), (1, 2)] {
            let Some(back) = own[from].inverse() else { continue };
            let moved = way.mul(own[to]).mul(back);
            for (x, y) in [(b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3])] {
                let ((x, y), (u, v)) = (way.apply(x, y), moved.apply(x, y));
                far = far.max((u - x).hypot(v - y));
            }
        }
        far
    }

    /// How far (texels) the transforms go over what has no bounds of its own,
    /// shown or not. Each is measured by itself, on the frame's corners. (So
    /// is one in the document, over a picture: a layer takes no fewer samples
    /// for being on a canvas.)
    fn unbounded(&self) -> f64 {
        let texel = self.ways[0].at[1].0[0];
        let mut looked = vec![false; self.ways.len()];
        let mut most = 0.0f64;
        for way in &self.endless {
            let mut at = *way as usize;
            while at != 0 && !std::mem::replace(&mut looked[at], true) {
                let way = &self.ways[at];
                at = way.parent as usize;
                if way.back != NONE || !self.moved_by(way.what).changes {
                    continue;
                }
                let m = &self.moved_by(way.what).what;
                let own = self.at.map(|t| m.at(self.local(way.clock, t)));
                // (What cannot be measured, at zero scale, moves if it changes.)
                if same(&own) {
                    continue;
                }
                for (a, b) in [(0, 2), (0, 1), (1, 2)] {
                    most = most.max(affine_motion_px(&self.fmt, &own[a], &own[b]) * texel);
                }
            }
        }
        most
    }

    /// How far (texels) something goes during the shutter at most, where the
    /// frame shows it: `at` puts it there, and it is in `b` at the frame's time.
    fn goes(&self, at: &[ops::Affine; 3], b: [f64; 4]) -> f64 {
        // (And a little past its edges, where a layer that is finished by a
        // transform still counted.)
        let [x0, y0, x1, y1] = self.seen.on;
        let Some(b) = self.seen.near(b, [0.02 * (x1 - x0), 0.02 * (y1 - y0)]) else {
            return 0.0;
        };
        let mut far = 0.0f64;
        // (At zero scale it is nowhere: its growth shows in the other pairs.)
        for (from, to) in [(0, 2), (0, 1), (1, 2)] {
            let Some(back) = at[from].inverse() else { continue };
            let moved = at[to].mul(back);
            for (x, y) in [(b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3])] {
                let (u, v) = moved.apply(x, y);
                far = far.max((u - x).hypot(v - y));
            }
        }
        far
    }

    /// Whether where something in `b` (texels, at the frame's time) is at any
    /// sample follows from where `at` puts it at the shutter's start, middle and
    /// end ([`BENDS`]).
    fn goes_on(&self, at: &[ops::Affine; 3], b: [f64; 4]) -> bool {
        // (What is farther out of the frame than anything goes doesn't show.)
        self.bends(at, b, self.travel + 64.0) <= BENDS
    }

    /// Where what does so is at the instant `t`.
    fn on_way(&self, at: &[ops::Affine; 3], t: f64) -> ops::Affine {
        carry::along(at, carry::part_of(&self.at, t))
    }

    /// How far through the shutter the instant `t` is: 0 at its start, 1 at its
    /// end.
    fn through(&self, t: f64) -> f64 {
        let long = self.at[2] - self.at[0];
        if long > 0.0 { (t - self.at[0]) / long } else { 0.5 }
    }

    /// Where a way leads at every one of `times`, worked out once: where that
    /// starts in `out`.
    fn along(&self, w: u32, times: &[f64], known: &mut [Option<u32>], out: &mut Vec<ops::Affine>) -> usize {
        if let Some(at) = known[w as usize] {
            return at as usize;
        }
        let way = &self.ways[w as usize];
        let all = self.seen.on;
        let at = if !way.changes {
            out.extend(times.iter().map(|_| way.at[1]));
            out.len() - times.len()
        } else if self.goes_on(&way.at, all) {
            out.extend(times.iter().map(|&t| self.on_way(&way.at, t)));
            out.len() - times.len()
        } else {
            let outer = self.along(way.parent, times, known, out);
            let start = out.len();
            for (s, &t) in times.iter().enumerate() {
                let own = match way.back {
                    NONE => {
                        let m = self.moved_by(way.what);
                        match m.changes {
                            true => m.what.at(self.local(way.clock, t)),
                            false => m.still,
                        }
                    }
                    b => self.undone(b, t),
                };
                out.push(out[outer + s].mul(own));
            }
            start
        };
        known[w as usize] = Some(at as u32);
        at
    }

    /// All `of` it as numbers, at the instants `times` of the shutter, or at the
    /// one of them that `alone` says, for a picture of `area`. `pictures`: how
    /// each of the canvas's pictures is drawn, if it shows, then its plates;
    /// `copies`: those of them that are copied first. `coarse`: how many times
    /// large soft shapes have half the texels across they should have, there
    /// being too many.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn scene(
        &self,
        of: Of,
        times: &[f64],
        alone: Option<usize>,
        pictures: &[Option<paint::Shown>],
        copies: Vec<paint::Copied>,
        area: paint::Area,
        coarse: i32,
    ) -> Result<Scene, RenderError> {
        let layers = self.layers(of);
        let (still, root, plates) = match of {
            Of::All(p) => (false, 0, p.len()),
            Of::One(p) => (true, p.scope, 0),
        };
        let mut b = Build {
            look: self,
            still,
            root,
            numbers: self.numbers(&layers, root),
            times,
            alone,
            soft_most: SOFT_MOST / 4f64.powi(coarse),
            scene: Scene {
                copies,
                ..Scene::new(if alone.is_some() { 1 } else { times.len() })
            },
            stops: Vec::new(),
            known: Vec::new(),
            mats: Vec::new(),
            cuts: HashMap::new(),
            pairs: HashMap::new(),
            tones: HashMap::new(),
            limbs: vec![Limb::default(); self.limbs.len()],
            softs: HashMap::new(),
            area,
            pictures,
        };
        // (Where the light of one part of a limb falls depends on all of it.)
        let things = || layers.iter().filter_map(Layer::thing);
        for x in things().filter(|x| x.limb != NONE) {
            let limb = &mut b.limbs[x.limb as usize];
            limb.morphs |= x.morphs && x.ends.is_none();
            limb.stops = limb.stops.max(self.stops(x, times.len())?);
        }
        for x in things() {
            b.limb(x)?;
        }
        for k in 0..self.limbs.len() {
            b.whole(k);
        }
        for l in &layers {
            let x = match l {
                Layer::Thing(x) if x.gone => continue,
                Layer::Thing(x) => *x,
                Layer::Plate(k, p) => {
                    b.plate(pictures.len() - plates + *k, p);
                    continue;
                }
            };
            b.thing(x)?;
        }
        b.scopes()?;
        let mut scene = b.scene;
        if still {
            scene
                .items
                .iter_mut()
                .chain(&mut scene.hidden)
                .for_each(|i| i.held = true);
        }
        scene.settle();
        Ok(scene)
    }
}

/// An outline as it is drawn: lines, and those they go to while the shutter is
/// open, if they do.
#[derive(Clone, Copy)]
struct Drawn<'a> {
    cut: &'a Arc<Cut>,
    to: Option<&'a Arc<Cut>>,
}

impl<'a> Drawn<'a> {
    /// That of a thing, when it has none of its own at each sample.
    fn of(x: &'a Thing) -> Drawn<'a> {
        match &x.ends {
            Some([a, b]) => Drawn { cut: a, to: Some(b) },
            None => Drawn {
                cut: x.cut.as_ref().expect("cut"),
                to: None,
            },
        }
    }

    fn all(&self) -> impl Iterator<Item = &'a Arc<Cut>> + use<'a> {
        [Some(self.cut), self.to].into_iter().flatten()
    }

    /// Its bounds where `m` puts it, at any time.
    fn bounds(&self, m: &ops::Affine) -> [f64; 4] {
        self.all()
            .fold(cuts::NOWHERE, |r, c| ops::union(r, cuts::bounds_of(c, m)))
    }
}

/// The parts of a limb, at every stop or for all of them.
#[derive(Debug, Clone, Default)]
struct Limb {
    /// Its item among the hidden ones, or the first of them.
    item: Option<u32>,
    /// All of it, or what it is at each stop where an outline of it is another
    /// at each.
    whole: Vec<Whole>,
    morphs: bool,
    each: bool,
    /// How many stops it has: no part of it has more.
    stops: usize,
    /// Per stop, its area and the length of its outlines (texels).
    size: Vec<[f64; 2]>,
    look: f64,
}

impl Limb {
    /// How many stops there are in a scene that is for one sample `alone`.
    fn whole_stops(&self, alone: Option<usize>) -> u32 {
        if alone.is_some() { 1 } else { self.stops as u32 }
    }
}

#[derive(Debug, Clone)]
struct Whole {
    parts: Vec<Part>,
    bounds: [f64; 4],
}

/// When something is drawn: at its stops, or, for one sample alone, at the one
/// it is at then.
#[derive(Debug, Clone)]
struct Stops {
    /// The instants of all of them.
    all: Rc<[f64]>,
    alone: Option<usize>,
}

impl Stops {
    /// Those it is drawn at.
    fn when(&self) -> &[f64] {
        match self.alone {
            Some(k) => &self.all[k..=k],
            None => &self.all,
        }
    }

    fn len(&self) -> usize {
        self.when().len()
    }

    /// The middle of the part of the shutter that the `k`th of these is in,
    /// when it is cut into `m`; its own when they are fewer.
    fn part(&self, m: usize, k: usize) -> f64 {
        let n = self.all.len();
        let k = self.alone.unwrap_or(k);
        if m >= n {
            return self.all[k];
        }
        let (first, past) = paint::stop(k * m / n, m, n);
        (self.all[first] + self.all[past - 1]) / 2.0
    }
}

/// What a path under a light has its tones from: its color, with a shade that is
/// kept warm or not, or those it says ([`light::Own::key`]).
#[derive(PartialEq, Eq, Hash)]
enum Paints {
    Color([u32; 4], bool),
    Own(([[u64; 3]; 3], Option<&'static str>)),
}

/// A scene being put together.
struct Build<'a> {
    look: &'a Look,
    /// It is a plate: carried pictures are where they were drawn.
    still: bool,
    /// The scope all of it is in, and which each of the look's is in the scene.
    root: u32,
    numbers: Vec<u32>,
    /// The samples of the frame, and the one of them it is for if it is for one.
    times: &'a [f64],
    alone: Option<usize>,
    /// Texels a soft shape's picture may have.
    soft_most: f64,
    scene: Scene,
    /// The stops of all that has as many, once asked for; per way, where its
    /// matrices at these start in `mats`.
    stops: Vec<Stops>,
    known: Vec<Vec<Option<u32>>>,
    mats: Vec<ops::Affine>,
    /// Where each cut is in the scene, and each two that follow one another
    /// there.
    cuts: HashMap<u64, u32>,
    pairs: HashMap<[u64; 2], u32>,
    /// The colors a light makes of one.
    tones: HashMap<(u32, Paints), [[f32; 3]; 3]>,
    limbs: Vec<Limb>,
    /// Where each soft picture is in the scene.
    softs: HashMap<u64, u32>,
    area: paint::Area,
    pictures: &'a [Option<paint::Shown>],
}

impl Build<'_> {
    /// The stops of what has `n` of them.
    fn stops(&mut self, n: usize) -> Stops {
        if let Some(s) = self.stops.iter().find(|s| s.all.len() == n) {
            return s.clone();
        }
        let samples = self.times.len();
        // (One that is for all of them is the frame's own time.)
        let of = |k: usize| match n {
            1 => self.look.at[1],
            _ => {
                let (first, past) = paint::stop(k, n, samples);
                (self.times[first] + self.times[past - 1]) / 2.0
            }
        };
        let s = Stops {
            all: (0..n).map(of).collect(),
            alone: self.alone.map(|s| s * n / samples),
        };
        self.stops.push(s.clone());
        self.known.push(vec![None; self.look.ways.len()]);
        s
    }

    /// Those of a thing.
    fn stops_of(&mut self, x: &Thing) -> Result<Stops, RenderError> {
        let n = match self.limbs.get(x.limb as usize) {
            Some(l) if l.morphs => l.stops,
            _ => self.look.stops(x, self.times.len())?,
        };
        Ok(self.stops(n))
    }

    /// Where a way leads at each of these: where that starts in `mats`.
    fn along(&mut self, way: u32, at: &Stops) -> usize {
        let k = self
            .stops
            .iter()
            .position(|s| s.all.len() == at.all.len())
            .expect("asked for");
        self.look.along(way, at.when(), &mut self.known[k], &mut self.mats)
    }

    /// Where a thing's shape is, at every stop it is drawn at.
    fn place(&mut self, x: &Thing, s: &Shape, when: &Stops) -> Vec<ops::Affine> {
        if !x.each || when.all.len() == 1 {
            return vec![x.at[1]];
        }
        let look = self.look;
        // (A blurred one's picture goes on farther than its outline.)
        let more = x.soft.map_or(0.0, |s| s.reach() * x.at[1].mul(s.back).stretch().0);
        let b = Drawn::of(x).bounds(&x.at[1]);
        if look.goes_on(&x.at, [b[0] - more, b[1] - more, b[2] + more, b[3] + more]) {
            return when.when().iter().map(|&t| look.on_way(&x.at, t)).collect();
        }
        let start = self.along(x.way, when);
        let put = |(k, &t): (usize, &f64)| look.put(s, &self.mats[start + k], t);
        when.when().iter().enumerate().map(put).collect()
    }

    fn put_matrix(&mut self, d: Drawn, at: &[ops::Affine], when: &[f64]) -> Data {
        let start = self.scene.words.len() as u32;
        for (k, m) in at.iter().enumerate() {
            let [a, b, c, d1, ..] = m.0;
            let [x, y] = d.cut.lines.middle;
            let through = d.to.map(|to| (self.look.through(when[k]), to.lines.middle));
            let (e, f) = match through {
                None => m.apply(x, y),
                Some((w, [p, q])) => m.apply(x + (p - x) * w, y + (q - y) * w),
            };
            self.scene
                .words
                .extend([a, b, c, d1, e, f].map(|v| (v as f32).to_bits()));
            self.scene.words.extend(through.map(|(w, _)| (w as f32).to_bits()));
        }
        Data {
            at: start,
            step: match (at.len() > 1, d.to) {
                (true, None) => 6,
                (true, Some(_)) => 7,
                (false, _) => 0,
            },
        }
    }

    fn put_cut(&mut self, d: Drawn) -> u32 {
        let list = &mut self.scene.cuts;
        let put = || {
            list.extend(d.all().cloned());
            (list.len() - d.all().count()) as u32
        };
        match d.to {
            None => *self.cuts.entry(d.cut.id).or_insert_with(put),
            Some(to) => *self.pairs.entry([d.cut.id, to.id]).or_insert_with(put),
        }
    }

    /// A part of a scene: `d` at `at`, at the instants `when`. Returns it, and
    /// where it is.
    fn part(&mut self, d: Drawn, at: &[ops::Affine], when: &[f64], turn: bool) -> (Part, [f64; 4]) {
        let bounds = at.iter().fold(cuts::NOWHERE, |r, m| ops::union(r, d.bounds(m)));
        let data = self.put_matrix(d, at, when);
        let part = Part {
            cut: self.put_cut(d),
            goes: d.to.is_some(),
            at: data,
            turned: turn,
            grow: at.iter().map(grow).fold(0.0, f64::max),
        };
        (part, bounds)
    }

    /// Notes a thing's part in its limb.
    fn limb(&mut self, x: &Thing) -> Result<(), RenderError> {
        if x.limb == NONE {
            return Ok(());
        }
        let look = self.look;
        let Leaf::Shape(k) = x.what else { return Ok(()) };
        let s = &look.canvas.shapes[k as usize];
        let limb = &self.limbs[x.limb as usize];
        let (morphs, stops) = (limb.morphs, limb.stops);
        let when = self.stops(stops);
        let at = self.place(x, s, &when);
        let cuts = match morphs {
            true => self.cuts(x, s, &when)?,
            false => vec![x.cut.clone().expect("cut")],
        };
        // (Parts that wind the other way are turned around, or they would cut
        // each other out where they overlap.)
        let turn = |cut: &Cut| cut.turned != (at[0].det() < 0.0);
        let mut parts = Vec::new();
        match morphs {
            false => parts.push(self.part(Drawn::of(x), &at, when.when(), turn(&cuts[0]))),
            true => {
                for k in 0..when.len() {
                    let cut = &cuts[k.min(cuts.len() - 1)];
                    let d = Drawn { cut, to: None };
                    parts.push(self.part(d, &at[k.min(at.len() - 1)..][..1], &when.when()[k..=k], turn(cut)));
                }
            }
        }
        let limb = &mut self.limbs[x.limb as usize];
        limb.each |= x.each;
        let none = Whole {
            parts: Vec::new(),
            bounds: cuts::NOWHERE,
        };
        limb.whole.resize(parts.len(), none);
        for (w, (part, bounds)) in limb.whole.iter_mut().zip(parts) {
            w.parts.push(part);
            w.bounds = ops::union(w.bounds, bounds);
        }
        limb.size.resize(when.len(), [0.0; 2]);
        for (k, total) in limb.size.iter_mut().enumerate() {
            let [a, l] = sized(&cuts[k.min(cuts.len() - 1)], &at[k.min(at.len() - 1)]);
            total[0] += a;
            total[1] += l;
        }
        Ok(())
    }

    /// The lines of shape `s` as thing `x`: those of all its stops, or of each
    /// when its outline is another at each (or in each part of them).
    fn cuts(&self, x: &Thing, s: &Shape, when: &Stops) -> Result<Vec<Arc<Cut>>, RenderError> {
        if !x.morphs {
            return Ok(vec![x.cut.clone().expect("cut")]);
        }
        if let Some([a, b]) = &x.ends {
            let mut last: Option<(f64, Arc<Cut>)> = None;
            let of = |k: usize| {
                let w = self.look.through(when.part(x.outlines as usize, k));
                if last.as_ref().is_none_or(|(v, _)| *v != w) {
                    last = Some((w, cuts::between(a, b, w)));
                }
                last.as_ref().expect("just made").1.clone()
            };
            return Ok((0..when.len()).map(of).collect());
        }
        let of = |k: usize| {
            let t = self.look.local(s.clock, when.part(x.outlines as usize, k));
            let key = geom::outline_key(&s.outline.node, t);
            s.outline.cut(key, x.level, t, &self.look.fmt, &s.id, x.view)
        };
        (0..when.len()).map(of).collect()
    }

    /// The whole of limb `k`, whose edges cut the light on its parts.
    fn whole(&mut self, k: usize) {
        let limb = &mut self.limbs[k];
        let stops = limb.whole_stops(self.alone);
        // (One part alone is its own edge.)
        if limb.whole.iter().all(|w| w.parts.len() < 2) {
            return;
        }
        limb.item = Some(self.scene.hidden.len() as u32);
        for (n, w) in limb.whole.iter_mut().enumerate() {
            let first = self.scene.parts.len() as u32;
            self.scene.parts.append(&mut w.parts);
            self.scene.hidden.push(Item {
                what: What::Hidden,
                scope: 0,
                paint: Data::default(),
                light: None,
                map: Data::default(),
                texture: None,
                bounds: w.bounds,
                parts: first..self.scene.parts.len() as u32,
                held: !limb.each,
                stops,
                own: 0,
                only: limb.morphs.then_some(n as u32),
            });
        }
    }

    fn thing(&mut self, x: &Thing) -> Result<(), RenderError> {
        match x.what {
            Leaf::Shape(k) => self.shape(x, k),
            Leaf::Soft(k) => self.soft(x, k),
            Leaf::Made(k) => self.made(x, k),
            Leaf::Pin(k) => self.pin(x, k),
            Leaf::Picture(k) => {
                let Some(shown) = self.pictures[k as usize] else {
                    return Ok(());
                };
                let carry = self.look.carried.get(&k).filter(|_| !self.still);
                let when = self.stops_shown(x, carry, &shown)?;
                // (One that goes nowhere lies there as it is.)
                let look = self.look;
                let goes = carry.filter(|c| look.seen.blurs(look.goes(&c.goes, look.seen.on)));
                let at = goes.map(|c| when.when().iter().map(|&t| c.put(t)).collect::<Vec<_>>());
                let fades = self.fades(x, &when);
                let held = !x.each && !x.flashes && shown.own == 0;
                self.picture(shown, at, &when, fades, x.scope, held);
                Ok(())
            }
        }
    }

    /// The picture `k`, which is that of a plate.
    fn plate(&mut self, k: usize, p: &Plate) {
        let Some(shown) = self.pictures[k] else { return };
        let when = match p.goes {
            Some(_) => self.stops(self.look.seen.stops(p.spans, self.times.len())),
            None => self.stops(1),
        };
        let at = p
            .goes
            .map(|g| when.when().iter().map(|&t| self.look.on_way(&g, t)).collect());
        self.picture(shown, at, &when, vec![1.0], p.scope, p.goes.is_none());
    }

    /// The stops of thing `x`, which shows such a picture that `carry` says how it
    /// goes of, if it is one that isn't drawn at every sample.
    fn stops_shown(&mut self, x: &Thing, carry: Option<&Carry>, shown: &paint::Shown) -> Result<Stops, RenderError> {
        match shown.own > 0 && carry.is_none() {
            true => Ok(self.stops(self.times.len())),
            false => self.stops_of(x),
        }
    }

    /// Which of its pictures `shown` is, for one sample alone.
    fn shown_alone(&self, shown: paint::Shown, when: &Stops) -> paint::Shown {
        let Some(k) = when.alone.filter(|_| shown.own > 1) else {
            return shown;
        };
        let n = (k * shown.own as usize / when.all.len()) as u32;
        let how = match shown.how {
            What::Picture(b) => What::Picture(b + n as u8),
            What::Copied(c) => What::Copied(c + n),
            how => how,
        };
        paint::Shown { how, own: 0, ..shown }
    }

    /// A picture that is as large as it is drawn, where these put it at each stop,
    /// if it goes.
    fn picture(
        &mut self,
        shown: paint::Shown,
        at: Option<Vec<ops::Affine>>,
        when: &Stops,
        fades: Vec<f32>,
        scope: u32,
        held: bool,
    ) {
        let look = self.look;
        let shown = self.shown_alone(shown, when);
        let paint = self
            .scene
            .put_each(fades.iter().flat_map(|k| [*k; 4]).collect(), fades.len());
        let (mut what, mut bounds, mut map) = (shown.how, shown.bounds, Data::default());
        if let Some(at) = at {
            // Where it was drawn: px of the frame, or its copy's texels.
            let (how, own) = match shown.how {
                What::Copied(c) => {
                    let [x, y] = self.scene.copies[c as usize].origin.map(|v| v as f64);
                    (What::MovedCopy(c), ops::Affine::translate(x, y))
                }
                What::Picture(b) => (What::Moved(b), look.ways[0].at[1]),
                _ => unreachable!("a picture"),
            };
            let v = at.iter().flat_map(|m| back_from(&m.mul(own))).collect();
            map = self.scene.put_each(v, at.len());
            let b = at
                .iter()
                .fold(cuts::NOWHERE, |r, m| ops::union(r, on_frame(shown.bounds, m)));
            (what, bounds) = (how, [b[0] - 2.0, b[1] - 2.0, b[2] + 2.0, b[3] + 2.0]);
        } else if let What::Copied(c) = shown.how {
            let [x, y] = self.scene.copies[c as usize].origin.map(|v| -v as f32);
            map = self.scene.put([1.0, 0.0, 0.0, 1.0, x, y, 1.0]);
        }
        self.scene.items.push(Item {
            what,
            scope: self.numbers[scope as usize],
            paint,
            light: None,
            map,
            texture: None,
            bounds,
            parts: 0..0,
            held,
            stops: when.len() as u32,
            own: shown.own,
            only: None,
        });
    }

    /// How much of a thing shows: once, or at each stop when that jumps while
    /// it moves, or leaps. (While it fades slowly where it is, it shows as much
    /// as it does on average.)
    fn fades(&self, x: &Thing, when: &Stops) -> Vec<f32> {
        let of = |t: &f64| self.look.fade(x.steady, x.varies, *t);
        match x.each || x.flashes {
            _ if x.varies == NONE => vec![x.fade],
            true => when.when().iter().map(of).collect(),
            false => vec![mean(&self.times.iter().map(of).collect::<Vec<_>>())],
        }
    }

    /// The color of shape `s`, and how much of it shows (see
    /// [`Build::fades`]): once, or at each stop. None when nothing does.
    #[allow(clippy::type_complexity)]
    fn colors(&self, x: &Thing, s: &Shape, when: &Stops) -> Result<Option<Vec<([f32; 4], f32)>>, RenderError> {
        let look = self.look;
        let fades = self.fades(x, when);
        let colors = match x.goes && look.turns(s)? {
            true => when
                .when()
                .iter()
                .map(|t| look.color(s, *t))
                .collect::<Result<Vec<_>, _>>()?,
            false => vec![look.color(s, look.at[1])?],
        };
        let n = colors.len().max(fades.len());
        let of = |k: usize| (colors[k.min(colors.len() - 1)], fades[k.min(fades.len() - 1)]);
        let all: Vec<_> = (0..n).map(of).collect();
        Ok(all.iter().any(|(c, f)| c[3] * f != 0.0).then_some(all))
    }

    /// A picture on its quad.
    fn pin(&mut self, x: &Thing, k: u32) -> Result<(), RenderError> {
        let look = self.look;
        let p = &look.canvas.pins[k as usize];
        let Some(shown) = self.pictures[p.picture as usize] else {
            return Ok(());
        };
        let node = &look.canvas.ops[p.op as usize].node;
        let goes = look.carried.get(&p.picture).filter(|_| !self.still);
        let when = self.stops_shown(x, goes, &shown)?;
        let shown = self.shown_alone(shown, &when);
        // (Texels of its frame, or of the copy, a px.)
        let device = look.ways[0].at[1].stretch().0;
        let (what, to) = match shown.how {
            What::Picture(b) => (What::Pin(b), ops::Affine::IDENTITY),
            What::Copied(c) => {
                let [x, y] = self.scene.copies[c as usize].origin.map(|v| -v as f64);
                (What::PinCopied(c), ops::Affine([device, 0.0, 0.0, device, x, y]))
            }
            _ => unreachable!("a picture"),
        };
        let n = if x.each { when.len() } else { 1 };
        let start = x.each.then(|| self.along(x.way, &when));
        let mut maps = Vec::with_capacity(21 * n);
        let mut bounds = cuts::NOWHERE;
        for s in 0..n {
            let at = match start {
                Some(a) => self.mats[a + s],
                None => look.ways[x.way as usize].at[1],
            };
            let t = if x.each { when.when()[s] } else { look.at[1] };
            // (Its picture as it is now: where that was drawn.)
            let own = goes.map_or(ops::Affine::IDENTITY, |g| g.put(t));
            let holds = on_frame(shown.bounds, &own).map(|v| v / device);
            let onto = ops::Affine::scale(1.0 / device, 1.0 / device);
            let to = match own.inverse() {
                _ if goes.is_none() => to,
                Some(back) => to.mul(onto).mul(back).mul(ops::Affine::scale(device, device)),
                None => ops::Affine([0.0; 6]),
            };
            let on = ops::pin(node, &look.fmt, look.local(p.clock, t)).filter(|p| {
                let r = p
                    .source
                    .iter()
                    .fold(ops::EMPTY, |r, c| ops::union(r, [c[0], c[1], c[0], c[1]]));
                holds[0] < r[2] + 2.0 && holds[1] < r[3] + 2.0 && holds[2] > r[0] - 2.0 && holds[3] > r[1] - 2.0
            });
            match on.and_then(|p| onto_quad(&p, &at, &to)) {
                Some((map, b)) => {
                    maps.extend(map);
                    bounds = ops::union(bounds, b);
                }
                // (Everywhere is far outside it.)
                None => {
                    maps.extend([0.0; 9]);
                    maps.extend([[0.0, 0.0, -1e9]; 4].concat());
                }
            }
        }
        if bounds[0] >= bounds[2] || bounds[1] >= bounds[3] {
            return Ok(());
        }
        let map = self.scene.put_each(maps, n);
        let fades = self.fades(x, &when);
        let paint = self.scene.put_each(fades.clone(), fades.len());
        self.scene.items.push(Item {
            what,
            scope: self.numbers[x.scope as usize],
            paint,
            light: None,
            map,
            texture: None,
            bounds,
            parts: 0..0,
            held: !x.each && !x.flashes && shown.own == 0,
            stops: when.len() as u32,
            own: shown.own,
            only: None,
        });
        Ok(())
    }

    fn made(&mut self, x: &Thing, k: u32) -> Result<(), RenderError> {
        let look = self.look;
        let m = &look.canvas.made[k as usize];
        let op = &look.canvas.ops[m.op as usize];
        let t = look.local(m.clock, look.at[1]);
        let pack = |t: f64, fade: f32| -> Result<Vec<f32>, RenderError> {
            let mut v = Vec::with_capacity(op.def.params + 1);
            v.push(fade);
            ops::pack(op.def, &op.id, &op.node, &look.fmt, t, None, &mut v)?;
            Ok(v)
        };
        let when = self.stops_of(x)?;
        let Some(kind) = m.kind else {
            let color = pack(t, 1.0)?;
            let fades = self.fades(x, &when);
            if color[4] == 0.0 || fades.iter().all(|f| *f == 0.0) {
                return Ok(());
            }
            let paint = fades
                .iter()
                .flat_map(|f| color[1..5].iter().map(move |v| v * f))
                .collect();
            let paint = self.scene.put_each(paint, fades.len());
            self.scene.items.push(Item {
                what: What::Fill,
                scope: self.numbers[x.scope as usize],
                paint,
                light: None,
                map: Data::default(),
                texture: None,
                bounds: [-1e9, -1e9, 1e9, 1e9],
                parts: 0..0,
                held: !x.each && !x.flashes,
                stops: when.len() as u32,
                own: 0,
                only: None,
            });
            return Ok(());
        };
        let n = when.len();
        let start = x.each.then(|| self.along(x.way, &when));
        let fades = self.fades(x, &when);
        let (mut paints, mut maps) = (Vec::new(), Vec::new());
        let mut bounds = cuts::NOWHERE;
        for s in 0..n {
            let at = match start {
                Some(a) => self.mats[a + s],
                None => look.ways[x.way as usize].at[1],
            };
            // (What holds still is painted as at the frame's time: see
            // [`Look::color`].)
            let lt = if x.goes { look.local(m.clock, when.when()[s]) } else { t };
            let v = pack(lt, fades[s.min(fades.len() - 1)])?;
            let r = match kind {
                SHAPE => ops::bounds(op.def, &op.node, &look.fmt, lt, &[], None),
                _ => ops::shown(op.def, &v[1..]),
            };
            bounds = ops::union(bounds, on_frame(r, &at));
            paints.extend(v);
            maps.extend(back_from(&at));
        }
        let paint = self.scene.put_each(paints, n);
        let map = self.scene.put_each(maps, n);
        self.scene.items.push(Item {
            what: What::Made(kind),
            scope: self.numbers[x.scope as usize],
            paint,
            light: None,
            map,
            texture: None,
            bounds,
            parts: 0..0,
            held: !x.each && !x.flashes,
            stops: when.len() as u32,
            own: 0,
            only: None,
        });
        Ok(())
    }

    fn shape(&mut self, x: &Thing, k: u32) -> Result<(), RenderError> {
        let look = self.look;
        let s = &look.canvas.shapes[k as usize];
        let when = self.stops_of(x)?;
        let at = self.place(x, s, &when);
        // (It may be somewhere else between the shutter's start, its middle and end.)
        let whole = match look.is_cut(x, s, &at, when.when()) {
            true => None,
            false => Some(look.whole(x)?),
        };
        let x = whole.as_ref().unwrap_or(x);
        let mid = look.local(s.clock, look.at[1]);
        let Some(colors) = self.colors(x, s, &when)? else {
            return Ok(());
        };
        // Its outline is another at each stop, or its limb's is.
        let own = x.morphs && x.ends.is_none();
        let limb = x.limb != NONE && self.limbs[x.limb as usize].morphs;
        let cuts = match own || limb {
            true => self.cuts(x, s, &when)?,
            false => vec![x.cut.clone().expect("cut")],
        };
        let reach = cuts
            .iter()
            .chain(x.ends.iter().flatten())
            .map(|c| c.lines.reach)
            .fold(0.0, f64::max);
        if at.iter().any(|m| !geom::placed_within(reach, m)) {
            return Err(RenderError::Endless(s.id.clone()));
        }
        let lit = self.lit(x, s, &at, &when, &cuts);
        let mut paints: Vec<f32> = Vec::with_capacity(12 * colors.len());
        for (color, fade) in &colors {
            let Some((_, op, t)) = &lit else {
                paints.extend(color.map(|v| v * fade));
                continue;
            };
            let node = &look.canvas.ops[*op as usize].node;
            let (own, warm) = s.lit.as_ref().map_or((None, false), |l| (l.tones, l.warm));
            let of = match own {
                Some(own) => Paints::Own(own.key()),
                None => Paints::Color(color.map(f32::to_bits), warm),
            };
            let tones = *self.tones.entry((x.light, of)).or_insert_with(|| match own {
                Some(own) => own.under(node, *t),
                None => light::moods(node, *t, *color, warm),
            });
            let all = tones.iter().flat_map(|c| [c[0], c[1], c[2], 1.0]);
            paints.extend(all.map(|v| v * color[3] * fade));
        }
        let paint = self.scene.put_each(paints, colors.len());
        let mut texture = None;
        if s.textured
            && let Some(node) = &s.node
        {
            let mut v: Vec<f32> = Vec::with_capacity(13 * at.len());
            for (k, m) in at.iter().enumerate() {
                let t = if x.each {
                    look.local(s.clock, when.when()[k])
                } else {
                    mid
                };
                match texture::Texture::of(node, t, *m) {
                    Some(t) => v.extend_from_slice(t.params()),
                    // (Nothing of it shows: none, at no strength.)
                    None => v.extend([0.0; 13]),
                }
            }
            if v.iter().any(|v| *v != 0.0) {
                texture = Some(self.scene.put_each(v, at.len()));
            }
        }
        let item = Item {
            what: What::Shape { even_odd: s.even_odd },
            scope: self.numbers[x.scope as usize],
            paint,
            light: lit.map(|l| l.0),
            map: Data::default(),
            texture,
            bounds: cuts::NOWHERE,
            parts: 0..0,
            held: !x.each && !x.flashes,
            stops: when.len() as u32,
            own: 0,
            only: None,
        };
        // One a stop, where its outline or its limb's is another at each.
        if !(own || limb && item.light.is_some()) {
            self.outline(&item, Drawn::of(x), &at, when.when(), None);
            return Ok(());
        }
        for (k, m) in at.iter().enumerate() {
            let cut = &cuts[k.min(cuts.len() - 1)];
            if cut.lines.lines.is_empty() {
                continue;
            }
            let mut item = item.clone();
            if let Some(l) = &mut item.light {
                l.edge = l.edge.map(|e| e + k as u32);
            }
            self.outline(
                &item,
                Drawn { cut, to: None },
                &[*m],
                &when.when()[k..=k],
                Some(k as u32),
            );
        }
        Ok(())
    }

    /// A blurred shape: its picture, and where that is at every stop.
    fn soft(&mut self, x: &Thing, k: u32) -> Result<(), RenderError> {
        let look = self.look;
        let s = &look.canvas.shapes[look.canvas.softs[k as usize].shape as usize];
        let on = x.soft.expect("measured");
        let when = self.stops_of(x)?;
        let Some(colors) = self.colors(x, s, &when)? else {
            return Ok(());
        };
        let at: Vec<ops::Affine> = self.place(x, s, &when).iter().map(|m| m.mul(on.back)).collect();
        let cuts = self.cuts(x, s, &when)?;
        let stops = when.len() as u32;
        if !x.morphs {
            return self.soft_picture(x, s, on, &colors, &cuts[0], &at, (stops, None));
        }
        for (k, (cut, m)) in cuts.iter().zip(&at).enumerate() {
            if !cut.lines.lines.is_empty() {
                self.soft_picture(x, s, on, &colors, cut, &[*m], (stops, Some(k as u32)))?;
            }
        }
        Ok(())
    }

    /// Adds the picture of `cut` spread as `on` says, where `at` puts it (from
    /// where it is blurred); it has so many stops, and shows at this one alone if
    /// at one.
    #[allow(clippy::too_many_arguments)]
    fn soft_picture(
        &mut self,
        x: &Thing,
        s: &Shape,
        mut on: Softly,
        colors: &[([f32; 4], f32)],
        cut: &Arc<Cut>,
        at: &[ops::Affine],
        (stops, only): (u32, Option<u32>),
    ) -> Result<(), RenderError> {
        let look = self.look;
        let mut keep;
        let (origin, size) = loop {
            let b = cuts::bounds_of(cut, &on.onto());
            let more = (on.reach() * on.density).ceil() + 2.0;
            let grown = [b[0] - more, b[1] - more, b[2] + more, b[3] + more];
            // What of it the frame shows, when it is large.
            let room = |r: [f64; 4]| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
            let side = |r: [f64; 4]| (r[2] - r[0]).max(r[3] - r[1]);
            let whole = room(grown) <= SOFT_WHOLE && side(grown) <= SOFT_WIDE / 2.0;
            keep = cut.still;
            let seen = match whole {
                true => grown,
                false => {
                    let o = self.area.origin.map(|v| v as f64);
                    let r = [
                        o[0],
                        o[1],
                        o[0] + self.area.size[0] as f64,
                        o[1] + self.area.size[1] as f64,
                    ];
                    let up = ops::Affine::scale(on.density, on.density);
                    let back = |m: &ops::Affine| m.inverse().map_or(cuts::NOWHERE, |i| on_frame(r, &up.mul(i)));
                    let v = at.iter().map(back).fold(cuts::NOWHERE, ops::union);
                    let mut v = [v[0] - more, v[1] - more, v[2] + more, v[3] + more];
                    // (A little more than that: it lasts while a camera goes
                    // on.)
                    if keep {
                        let step = |k: usize, v: f64| {
                            if k < 2 {
                                (v / SOFT_STEP).floor()
                            } else {
                                (v / SOFT_STEP).ceil()
                            }
                        };
                        v = std::array::from_fn(|k| step(k, v[k]) * SOFT_STEP);
                    }
                    [
                        grown[0].max(v[0]),
                        grown[1].max(v[1]),
                        grown[2].min(v[2]),
                        grown[3].min(v[3]),
                    ]
                }
            };
            if !(seen[0] < seen[2] && seen[1] < seen[3]) {
                return Ok(());
            }
            if room(seen) <= self.soft_most && side(seen) <= SOFT_WIDE {
                let origin = [seen[0].floor() as i64, seen[1].floor() as i64];
                let size = [
                    (seen[2].ceil() as i64 - origin[0]) as u32,
                    (seen[3].ceil() as i64 - origin[1]) as u32,
                ];
                break (origin, size);
            }
            on.density /= 2.0;
        };
        let onto = on.onto();
        let texture = match &s.node {
            Some(node) if s.textured => {
                let own = ops::Affine::translate(-origin[0] as f64, -origin[1] as f64).mul(onto);
                let t = look.local(s.clock, look.at[1]);
                let of = |m| texture::Texture::of(node, t, m).map(|t| std::array::from_fn(|k| t.params()[k]));
                // (No finer than the frame's own texels show it, in small
                // steps: a picture lasts while a camera zooms.)
                let shown: Option<[f32; 13]> = of(at[at.len() / 2].mul(on.turn));
                of(own).zip(shown).map(|(mut t, f): ([f32; 13], _)| {
                    t[8] = t[8].max(((f[8].log2() * 16.0).round() / 16.0).exp2());
                    t
                })
            }
            _ => None,
        };
        // (A plain one's color is laid on as it is shown. A texture is part of
        // the picture, in the color that shows most.)
        let inside = match texture {
            Some(_) => colors
                .iter()
                .map(|c| c.0)
                .max_by(|a, b| a[3].total_cmp(&b[3]))
                .expect("one at least"),
            None => [1.0; 4],
        };
        let outside = colors.iter().flat_map(|(c, f)| match texture {
            Some(_) => [f * c[3] / inside[3]; 4],
            None => c.map(|v| v * f),
        });
        let paint = self.scene.put_each(outside.collect(), colors.len());
        let mut h = std::collections::hash_map::DefaultHasher::new();
        cut.id.hash(&mut h);
        onto.0.map(f64::to_bits).hash(&mut h);
        (on.sigma * on.density).to_bits().hash(&mut h);
        (origin, size, s.even_odd).hash(&mut h);
        inside.map(f32::to_bits).hash(&mut h);
        texture.map(|t: [f32; 13]| t.map(f32::to_bits)).hash(&mut h);
        let key = h.finish();
        let list = &mut self.scene.softs;
        let known = self.softs.get(&key).copied();
        let number = known.unwrap_or(list.len() as u32);
        if known.is_none() {
            // (Lines far outside it are cut off, as those of a shape.)
            let b = cuts::bounds_of(cut, &onto);
            let far = |k: usize| {
                let o = origin[k] as f64;
                b[k] - o < -cuts::FAR || b[k + 2] - o > size[k] as f64 + cuts::FAR
            };
            let (cut, onto) = match far(0) || far(1) {
                true => (cuts::near(cut, &onto, origin, size, 0.0), ops::Affine::IDENTITY),
                false => (cut.clone(), onto),
            };
            let [a, b, c, d, ..] = onto.0;
            let [mx, my] = cut.lines.middle;
            let (e, f) = onto.apply(mx, my);
            let (e, f) = (e - origin[0] as f64, f - origin[1] as f64);
            list.push(paint::Soft {
                key,
                size,
                sigma: (on.sigma * on.density) as f32,
                cut: cut.clone(),
                at: [a, b, c, d, e, f].map(|v| v as f32),
                grow: grow(&onto),
                even_odd: s.even_odd,
                keep,
                color: inside,
                texture,
            });
            self.softs.insert(key, number);
        }
        // From the frame to its texels.
        let from = ops::Affine::scale(1.0 / on.density, 1.0 / on.density)
            .mul(ops::Affine::translate(origin[0] as f64, origin[1] as f64));
        let mut maps = Vec::with_capacity(7 * at.len());
        let mut bounds = cuts::NOWHERE;
        for m in at {
            let m = m.mul(from);
            maps.extend(back_from(&m));
            bounds = ops::union(bounds, on_frame([0.0, 0.0, size[0] as f64, size[1] as f64], &m));
        }
        let map = self.scene.put_each(maps, at.len());
        self.scene.items.push(Item {
            what: What::Soft(number),
            scope: self.numbers[x.scope as usize],
            paint,
            light: None,
            map,
            texture: None,
            bounds,
            parts: 0..0,
            held: !x.each && !x.flashes,
            stops,
            own: 0,
            only,
        });
        Ok(())
    }

    /// Adds `item` with the outline `d` where `at` puts it, at the instants
    /// `when`.
    fn outline(&mut self, item: &Item, d: Drawn, at: &[ops::Affine], when: &[f64], only: Option<u32>) {
        let o = self.area.origin.map(|v| v as f64);
        let [w, h] = self.area.size.map(f64::from);
        let far = |m: &ops::Affine| {
            let b = d.bounds(m);
            let f = cuts::FAR;
            b[0] - o[0] < -f || b[1] - o[1] < -f || b[2] - o[0] > w + f || b[3] - o[1] > h + f
        };
        if at.iter().any(far) {
            // The lines of each, as far as the picture shows them.
            let margin = item.light.map_or(0.0, |l| l.reach);
            for (k, m) in at.iter().enumerate() {
                let cut = match d.to {
                    None => d.cut.clone(),
                    Some(to) => cuts::between(d.cut, to, self.look.through(when[k])),
                };
                let here = cuts::near(&cut, m, self.area.origin, self.area.size, margin);
                if here.lines.lines.is_empty() {
                    continue;
                }
                let only = if at.len() > 1 { Some(k as u32) } else { only };
                let d = Drawn { cut: &here, to: None };
                let (part, bounds) = self.part(d, &[ops::Affine::IDENTITY], &when[k..=k], false);
                self.add(item, part, bounds, only);
            }
            return;
        }
        let (part, bounds) = self.part(d, at, when, false);
        self.add(item, part, bounds, only);
    }

    fn add(&mut self, item: &Item, part: Part, bounds: [f64; 4], only: Option<u32>) {
        let first = self.scene.parts.len() as u32;
        self.scene.parts.push(part);
        self.scene.items.push(Item {
            bounds,
            parts: first..first + 1,
            held: item.held && only.is_none(),
            own: item.own,
            only,
            ..item.clone()
        });
    }

    /// The light on a shape at `at`, when one falls on it: its numbers, its
    /// node, and its own time.
    fn lit(
        &mut self,
        x: &Thing,
        s: &Shape,
        at: &[ops::Affine],
        when: &Stops,
        cuts: &[Arc<Cut>],
    ) -> Option<(Lit, u32, f64)> {
        if x.light == UNLIT {
            return None;
        }
        let look = self.look;
        let sh = &look.lights[x.light as usize];
        let node = &look.canvas.ops[sh.op as usize].node;
        let t = look.local(sh.clock, look.at[1]);
        let point = ops::text(node, "kind") == Some("point");
        let start = x.each.then(|| self.along(sh.way, when));
        let num = |k: &str, d: f64| light::num(node, k, t, d);
        let flicker = num("flicker", 0.0);
        let waver = match flicker > 0.0 {
            true => 1.0 - flicker + ultrafast_graph::expr::wiggle(t, 5.0, flicker, 21.0),
            false => 1.0,
        };
        let unit = |v: f64| v.clamp(0.0, 1.0) as f32;
        let strengths = [unit(num("lit", 1.0) * waver), unit(num("shade", 1.0))];
        let reach = reach_of(node, t);
        let own = s.lit.as_deref();
        let fixed = own.is_some_and(|o| o.widths.iter().any(Option::is_some));
        let base = [num("lit_width", LIT_WIDTH), num("shade_width", SHADE_WIDTH)];
        let place = look.shines_from(node, t);
        let mut words = Vec::with_capacity(9 * at.len());
        let mut look_far = 0.0f64;
        for (k, m) in at.iter().enumerate() {
            let to = match start {
                Some(a) => self.mats[a + k],
                None => look.ways[sh.way as usize].at[1],
            };
            let scale = scale_of(m);
            let [px, py, per_texel] = falls(node, t, place, &to).filter(|_| scale.is_finite())?;
            let lt = look.local(s.clock, if x.each { when.when()[k] } else { look.at[1] });
            let width = |k: usize| {
                let own = own.and_then(|o| o.widths[k].as_ref()).map(|w| w.at(lt)[0]);
                own.unwrap_or(base[k]).max(0.0) * scale
            };
            let mut widths = [width(0), width(1)];
            if !fixed {
                let [area, length] = match x.limb {
                    NONE => sized(&cuts[k.min(cuts.len() - 1)], m),
                    // (It may have more stops: at the middle one then.)
                    l => {
                        let size = &self.limbs[l as usize].size;
                        size[(2 * k + 1) * size.len() / (2 * at.len())]
                    }
                };
                if length > 0.0 {
                    // (A long strip w wide has 2 * area / length = w.)
                    let most = THIN * 2.0 * area / length;
                    widths[1] = widths[1].min((most - widths[0]).max(0.0));
                }
            }
            look_far = look_far.max(widths[0]).max(widths[1]);
            words.extend([
                point as u8 as f32,
                px,
                py,
                widths[0] as f32,
                widths[1] as f32,
                strengths[0],
                strengths[1],
                reach,
                per_texel,
            ]);
        }
        let edge = match x.limb {
            NONE => None,
            l => self.limbs[l as usize].item,
        };
        let l = Lit {
            data: self.scene.put_each(words, at.len()),
            edge,
            reach: look_far + 2.0,
        };
        if let Some(e) = edge {
            // (How far what reads it looks.)
            let limb = &mut self.limbs[x.limb as usize];
            limb.look = limb.look.max(l.reach);
            for h in &mut self.scene.hidden[e as usize..][..limb.whole.len()] {
                h.map.at = limb.look.ceil() as u32;
            }
        }
        Some((l, sh.op, t))
    }

    /// The scene's scopes.
    fn scopes(&mut self) -> Result<(), RenderError> {
        let look = self.look;
        let mut out: Vec<paint::Scope> = Vec::with_capacity(look.scopes.len());
        let mut depth = 0;
        for (k, s) in look
            .scopes
            .iter()
            .enumerate()
            .filter(|(k, _)| self.numbers[*k] != NONE)
            .collect::<Vec<_>>()
        {
            if k == self.root as usize {
                out.push(paint::Scope {
                    stops: 1,
                    ..Default::default()
                });
                continue;
            }
            let (at, len) = s.params;
            let when = self.stops(look.scope_stops(s, self.times.len()));
            let n = when.len();
            let params = match s.varies {
                Varies::Fade(steady, list) => {
                    let of = |&t: &f64| look.fade(steady, list, t);
                    match s.each {
                        true => self.scene.put_each(when.when().iter().map(of).collect(), n),
                        false => self.scene.put([mean(&self.times.iter().map(of).collect::<Vec<_>>())]),
                    }
                }
                Varies::Op(what, clock) if s.each => {
                    let of = |&t: &f64| look.params(what, look.local(clock, t));
                    let all: Vec<Vec<f32>> = when.when().iter().map(of).collect::<Result<_, _>>()?;
                    self.scene.put_each(all.concat(), n)
                }
                _ => self
                    .scene
                    .put(look.words[at as usize..(at + len) as usize].iter().copied()),
            };
            // (Only a crop looks at places.)
            let mut map = Data::default();
            if s.crops() {
                let way = &look.ways[s.way as usize];
                let start = (when.all.len() > 1).then(|| self.along(s.way, &when));
                let v: Vec<f32> = match start {
                    Some(a) => self.mats[a..a + n].iter().flat_map(back_from).collect(),
                    None => back_from(&way.at[1]).to_vec(),
                };
                map = self.scene.put_each(v, if start.is_some() { n } else { 1 });
            }
            let parent = self.numbers[s.parent as usize];
            let deep = out[parent as usize].depth + 1;
            depth = depth.max(deep);
            out.push(paint::Scope {
                kind: s.kind,
                parent,
                depth: deep,
                params,
                map,
                stops: n as u32,
            });
        }
        // (Never more than the plan counted: the shaders have no room for them.)
        debug_assert!(depth as usize <= MOST_SCOPES, "{depth} scopes in one another");
        if depth as usize > MOST_SCOPES {
            return Err(RenderError::NoCanvases);
        }
        self.scene.scopes = out;
        self.scene.depth = depth;
        Ok(())
    }
}

/// How far a light reaches (px of its own space; 0: all the way).
fn reach_of(node: &Node, t: f64) -> f32 {
    light::num(node, "reach", t, 0.0).max(0.0) as f32
}

/// Where light `node` is at its time `t` (texels), or which way it shines from
/// `place` ([`Look::shines_from`]), where `to` puts its space, and how far of its
/// reach a texel is. None where that has no size.
fn falls(node: &Node, t: f64, place: [f64; 2], to: &ops::Affine) -> Option<[f32; 3]> {
    let point = ops::text(node, "kind") == Some("point");
    let scale = scale_of(to);
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    let (px, py) = to.apply(place[0], place[1]);
    let [px, py] = match point {
        true => [px, py],
        false => {
            // (A direction turns with the space it is in, but isn't moved.)
            let o = to.apply(0.0, 0.0);
            let (x, y) = (px - o.0, py - o.1);
            let len = x.hypot(y).max(1e-12);
            [x / len, y / len]
        }
    };
    let per_texel = light::per_texel(point, reach_of(node, t), scale);
    Some([px as f32, py as f32, per_texel])
}

fn mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len() as f32
}

/// The area and the length of an outline under `m` (texels).
fn sized(cut: &Cut, m: &ops::Affine) -> [f64; 2] {
    let [a, b, c, d, ..] = m.0;
    let det = m.det().abs();
    let (x, y) = (a.hypot(b), c.hypot(d));
    let [area, length] = cut.size();
    // (Turned and scaled the same both ways, lengths are, too.)
    if (x - y).abs() <= 1e-3 * x.max(y) && (a * c + b * d).abs() <= 1e-3 * x * y {
        return [area * det, length * det.sqrt()];
    }
    let mut long = 0.0;
    for l in &cut.lines.lines {
        let (dx, dy) = ((l[2] - l[0]) as f64, (l[3] - l[1]) as f64);
        long += (a * dx + c * dy).hypot(b * dx + d * dy);
    }
    [area * det, long]
}

/// From texels of the frame to the space `m` puts there: six numbers, and how
/// many px of it a texel is.
fn back_from(m: &ops::Affine) -> [f32; 7] {
    match m.inverse() {
        Some(i) => {
            let [a, b, c, d, e, f] = i.0.map(|v| v as f32);
            [a, b, c, d, e, f, i.det().abs().sqrt() as f32]
        }
        // (It has no size: everything is far outside it.)
        None => [0.0, 0.0, 0.0, 0.0, -1e9, -1e9, 1.0],
    }
}

/// What puts the corners `a` of something on `b` without bending it, if anything
/// does.
fn carries(a: &[(f64, f64); 4], b: &[(f64, f64); 4]) -> Option<ops::Affine> {
    // From a unit square to three of them.
    let onto = |q: &[(f64, f64); 4]| {
        let [o, u, _, v] = *q;
        ops::Affine([u.0 - o.0, u.1 - o.1, v.0 - o.0, v.1 - o.1, o.0, o.1])
    };
    let m = onto(b).mul(onto(a).inverse()?);
    let (x, y) = m.apply(a[2].0, a[2].1);
    ((x - b[2].0).hypot(y - b[2].1) <= 1.0 / 16.0).then_some(m)
}

/// What the painter reads of a picture on a quad that `at` puts on the frame:
/// the projection from the frame's texels to the picture (its px under `to`),
/// and the quad's edges in texels of the frame; and where it is there. None
/// when nothing of it shows.
fn onto_quad(pin: &ops::Pin, at: &ops::Affine, to: &ops::Affine) -> Option<([f32; 21], [f64; 4])> {
    let back = at.inverse()?;
    let [a, b, c, d, e, f] = back.0;
    // A row of numbers for px, for texels.
    let on = |r: [f64; 3]| [r[0] * a + r[1] * b, r[0] * c + r[1] * d, r[0] * e + r[1] * f + r[2]];
    let row = |k: usize| on([pin.back[k * 3], pin.back[k * 3 + 1], pin.back[k * 3 + 2]]);
    let (x, y, w) = (row(0), row(1), row(2));
    let corners = pin.quad.map(|p| at.apply(p[0], p[1]));
    // (How far off a point is comes to 1 in the middle of the quad.)
    let mid = [0, 1].map(|k| pin.quad.iter().map(|p| p[k]).sum::<f64>() / 4.0);
    let (mx, my) = at.apply(mid[0], mid[1]);
    let far = w[0] * mx + w[1] * my + w[2];
    if !(far > 0.0 && far.is_finite()) {
        return None;
    }
    let [ta, tb, tc, td, te, tf] = to.0;
    let put = |p: f64, q: f64, r: f64| std::array::from_fn::<f64, 3, _>(|k| (p * x[k] + q * y[k] + r * w[k]) / far);
    let rows = [put(ta, tc, te), put(tb, td, tf), w.map(|v| v / far)];
    // (An edge is smoothed over a texel.)
    let texel = back.det().abs().sqrt();
    let edges = pin.edges.map(|l| on(l).map(|v| v / texel));
    let mut out = [0.0f32; 21];
    for (o, v) in out.iter_mut().zip(rows.iter().flatten().chain(edges.iter().flatten())) {
        *o = *v as f32;
    }
    let b = corners
        .iter()
        .fold(cuts::NOWHERE, |r, &(x, y)| ops::union(r, [x, y, x, y]));
    let b = [b[0] - 1.0, b[1] - 1.0, b[2] + 1.0, b[3] + 1.0];
    (b.iter().all(|v| v.is_finite())).then_some((out, b))
}

/// The bounds on the frame of what is in `r` under `m`.
fn on_frame(r: ops::Rect, m: &ops::Affine) -> [f64; 4] {
    if r[0] >= r[2] || r[1] >= r[3] {
        return cuts::NOWHERE;
    }
    if r.iter().any(|v| v.abs() > 1e8) {
        return [-1e9, -1e9, 1e9, 1e9];
    }
    let half = [(r[2] - r[0]) / 2.0, (r[3] - r[1]) / 2.0];
    cuts::around([(r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0], half, m)
}
