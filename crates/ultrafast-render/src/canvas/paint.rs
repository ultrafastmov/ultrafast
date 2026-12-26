//! What a canvas shows at a frame, as the GPU reads it, and drawing that.
//!
//! A [`Scene`] is all of it as numbers: its items from the bottom up, where
//! their outlines are at every sample of the blur, their paints, and the
//! layers they are in. It is worked out without the GPU (and may be on
//! another thread); [`Scene::pack`] lays it out for the kernels
//! (`shaders/canvas*.slang`), and [`Painter`] draws it.

use super::cuts::{self, Cut};
use super::*;
use std::ops::Range;

/// Side of a tile, texels.
pub(super) const TILE: i64 = 16;
pub(super) use super::cuts::BLOCK;
/// Words of the header, an item, a scope and a block (the shaders' own).
const HEADER: usize = 32;
const ITEM: usize = 16;
const SCOPE: usize = 9;
const BLOCK_WORDS: usize = 6;
// What an item is (canvas.slang).
const SHAPE: u32 = 0;
const HIDDEN: u32 = 1;
const PICTURE: u32 = 2;
const FILL: u32 = 3;
const SOFT: u32 = 4;
const MADE: u32 = 5;
const PIN: u32 = 6;
const PINNED: u32 = 7;
const MOVED: u32 = 8;
const SHIFTED: u32 = 9;
const EVEN_ODD: u32 = 16;
const SMOOTH: u32 = 16;
const SINGLE: u32 = 128;
const SOLID: u32 = 16;
const HELD: u32 = 32;
const LIT: u32 = 64;
const OWN: u32 = 64;
const TEXTURED: u32 = 128;
// A tile's steps (canvas_steps.slang): places in a chunk of them, words of a
// mask, and how many samples there may be at once.
const CHUNK: usize = 8;
const MASK: usize = 128;
pub(super) const STEPPED: usize = 16;
/// How many painters there are, and threadgroups in a dispatch.
pub(super) const PAINTERS: usize = 13;
pub(super) const RUN: usize = 65535;

// How a block's lines are taken (canvas_lines.slang).
const TURNED: u32 = 256;
const EACH: u32 = 512;
const GOES: u32 = 1024;

// What a scope does with what is in it (canvas_paint.slang).
/// Shows part of it.
pub(super) const FADE: u32 = 0;
/// A function of its color.
pub(super) const CHANGE: u32 = 1;
/// A function of its front and the rest of it.
pub(super) const BOTH: u32 = 2;
/// The front of such a pair.
pub(super) const FRONT: u32 = 3;
/// How a pair is laid over one another: these two are linear in either.
pub(super) const COMPOSITE: u32 = 1;
pub(super) const MIX: u32 = 4;
/// Faded, and blended with what lies below.
pub(super) const BLEND: u32 = 4;
/// Shows what lies below it, in the scope it is in, where this is.
pub(super) const MATTE: u32 = 5;
/// (Added:) nothing of it shows where its front or its matte is not.
pub(super) const WANTS: u32 = 128;
/// (What the shaders know of one besides:) some matte is right in it,
/// something that is blended with what lies below that.
const MATTED: u32 = 1;
const BLENDED: u32 = 2;

/// Numbers of a scene: once for all stops of what they are of, or a set for
/// each.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Data {
    /// Where they start in [`Scene::words`].
    pub at: u32,
    /// How far on the next stop's are (0: the same for all).
    pub step: u32,
}

/// What an item draws.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum What {
    /// Its parts' outline.
    Shape {
        even_odd: bool,
    },
    /// An outline that is only looked up: a limb's whole.
    Hidden,
    /// Another group's picture, by its binding.
    Picture(u8),
    /// One there was no binding left for: of [`Scene::copies`].
    Copied(u32),
    /// Such pictures put on a quad.
    Pin(u8),
    PinCopied(u32),
    /// Such pictures that are elsewhere at each sample.
    Moved(u8),
    MovedCopy(u32),
    /// One color all over.
    Fill,
    /// A soft picture: of [`Scene::softs`].
    Soft(u32),
    /// Worked out per texel, by its kind (`made` in canvas_paint.slang).
    Made(u8),
}

/// The light on a shape.
#[derive(Debug, Clone, Copy)]
pub(super) struct Lit {
    pub data: Data,
    /// The item whose edges cut it: of [`Scene::hidden`], or its own.
    pub edge: Option<u32>,
    /// How far (texels) from a texel it looks.
    pub reach: f64,
}

/// One thing a scene shows.
#[derive(Debug, Clone)]
pub(super) struct Item {
    pub what: What,
    pub scope: u32,
    pub paint: Data,
    pub light: Option<Lit>,
    /// From the picture's texels to its own space (soft and made ones).
    pub map: Data,
    pub texture: Option<Data>,
    /// Where it can be, at any sample (texels of the frame).
    pub bounds: [f64; 4],
    /// Of [`Scene::parts`].
    pub parts: Range<u32>,
    /// It is the same at every sample.
    pub held: bool,
    /// How many stops it has: it is drawn once for all samples that are at one
    /// ([`stops`]).
    pub stops: u32,
    /// How many pictures it shows, if not one: that and those that follow it, each
    /// at as many of its stops.
    pub own: u32,
    /// The one of them it shows at.
    pub only: Option<u32>,
}

impl Item {
    /// How many times it is drawn for `samples` samples in a row, at most.
    fn sets(&self, samples: usize) -> usize {
        if self.only.is_some() {
            1
        } else {
            samples.min(self.stops as usize)
        }
    }
}

/// How many stops do for something that should have `wanted` at least, of
/// `samples` samples: that many, if not fewer of 1, 2, 3, 4, 6, 8, 12 ... are
/// enough. (Halves of one another begin and end together, so in a tile of
/// things that have several counts of them few samples are unlike the one
/// before.)
pub(crate) fn stops(wanted: f64, samples: usize) -> usize {
    stops_in(wanted, samples, 1)
}

/// The same for something that has as many in each of so many `pieces` of the
/// shutter.
pub(super) fn stops_in(wanted: f64, samples: usize, pieces: usize) -> usize {
    let mut some = CODES.map(coded).take_while(|n| *n < samples);
    some.find(|n| *n as f64 >= wanted && n.is_multiple_of(pieces))
        .unwrap_or(samples)
}

/// The shaders are told of these by five bits (`stop_at` in canvas.slang).
const CODES: Range<u32> = 1..32;

fn coded(code: u32) -> usize {
    if code < 2 {
        1
    } else {
        (2 + (code as usize & 1)) << (code / 2 - 1)
    }
}

/// Which sample of `samples` stop `k` of `stops` begins with, and the one past
/// its last.
pub(crate) fn stop(k: usize, stops: usize, samples: usize) -> (usize, usize) {
    ((k * samples).div_ceil(stops), ((k + 1) * samples).div_ceil(stops))
}

/// The bits for `stops` of them. (None of them for one a sample.)
fn code(stops: u32, samples: usize) -> u32 {
    let stops = stops as usize;
    if stops == samples && stops != 1 {
        return 0;
    }
    let code = CODES.clone().find(|c| coded(*c) == stops);
    code.expect("one of these") << 27
}

/// Lines of an item's outline.
#[derive(Debug, Clone, Copy)]
pub(super) struct Part {
    /// Of [`Scene::cuts`].
    pub cut: u32,
    /// Its lines go from that cut's to those of the one after it.
    pub goes: bool,
    /// The matrix from the cut's middle to texels of the frame, six numbers;
    /// then, if they go, how far they are.
    pub at: Data,
    /// Turned around: it winds the other way than it is written.
    pub turned: bool,
    /// How much longer its lines get, at most: |dx| + |dy| after over before.
    pub grow: f64,
}

/// Layers that are faded, changed or joined together.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Scope {
    /// What it does, and which function (canvas_paint.slang).
    pub kind: u32,
    pub parent: u32,
    pub depth: u32,
    pub params: Data,
    pub map: Data,
    /// How many stops it has, as an item does.
    pub stops: u32,
}

/// A soft picture: a shape drawn sharp in a space of its own, then blurred.
#[derive(Debug, Clone)]
pub(super) struct Soft {
    /// Two with the same key are the same picture.
    pub key: u64,
    /// Texels.
    pub size: [u32; 2],
    /// How far it is spread, texels (the deviation).
    pub sigma: f32,
    /// What it blurs, from its middle to the picture's texels, and by which
    /// rule it is filled.
    pub cut: Arc<Cut>,
    pub at: [f32; 6],
    pub grow: f64,
    pub even_odd: bool,
    /// Later frames may show it, too.
    pub keep: bool,
    pub color: [f32; 4],
    /// (From the picture's texels.)
    pub texture: Option<[f32; 13]>,
}

/// Texels far the weights of a soft picture's blur go, at most
/// (canvas_soft.slang).
const FAR: i32 = 12;

impl Soft {
    /// One number a texel does: it has one color, which is laid on as it is
    /// shown.
    pub fn single(&self) -> bool {
        self.texture.is_none()
    }

    /// What `canvas_soft` reads of it, drawn at `from` and kept at `to`.
    pub fn data(&self, from: [u32; 2], to: [u32; 2]) -> [u32; 8] {
        let (fall, far) = self.weights();
        let ([w, h], [x, y]) = (self.size, to);
        [
            from[0],
            from[1],
            w,
            h,
            x | y << 16,
            fall.to_bits(),
            far as u32,
            self.single() as u32,
        ]
    }

    /// The weights it is blurred with, `exp(-fall * i * i)` at `i` texels, and
    /// how many texels far they go. They are those that make it as wide as it
    /// should be with what else widens it: its texels, and the curve it is
    /// read by (a third and a twelfth of a texel, squared, on average).
    fn weights(&self) -> (f32, i32) {
        /// How wide a bell is that is cut off at three times its spread, next
        /// to one that is not (squared). (All blurs are cut off there.)
        const CUT: f64 = 0.97334;
        let sigma = self.sigma as f64;
        let wanted = CUT * sigma * sigma - 5.0 / 12.0;
        if !(wanted > 1e-4) {
            return (0.0, 0);
        }
        // (The curve goes on a little farther.)
        let far = ((3.0 * sigma - 1.0).ceil() as i32).clamp(1, FAR);
        let wide = |fall: f64| {
            let (mut sum, mut all) = (0.0, 0.5);
            for i in 1..=far {
                let (x, w) = ((i * i) as f64, (-fall * (i * i) as f64).exp());
                (sum, all) = (sum + x * w, all + w);
            }
            sum / all
        };
        // Wider the less they fall.
        let (mut least, mut most) = (0.0, 50.0);
        for _ in 0..48 {
            let mid = (least + most) / 2.0;
            match wide(mid) > wanted {
                true => least = mid,
                false => most = mid,
            }
        }
        (((least + most) / 2.0) as f32, far)
    }
}

/// Another group's picture, copied to be read as a soft one is.
#[derive(Debug, Clone, Copy)]
pub(super) struct Copied {
    /// Which of the inputs that show.
    pub input: usize,
    /// What of the frame's grid it shows (texels).
    pub origin: [i64; 2],
    pub size: [u32; 2],
}

/// Where a picture is that a scene shows.
#[derive(Debug, Clone, Copy)]
pub(super) struct Shown {
    /// Texels of the frame.
    pub bounds: [f64; 4],
    pub how: What,
    /// It is another at some samples than at others: this and so many less one that
    /// follow it, each for some samples in a row (0: it is one).
    pub own: u32,
}

/// All a canvas shows at a frame.
#[derive(Debug, Default)]
pub(super) struct Scene {
    /// Samples of the frame.
    pub samples: usize,
    /// Painted, the bottom one first.
    pub items: Vec<Item>,
    /// Only looked up.
    pub hidden: Vec<Item>,
    pub parts: Vec<Part>,
    pub cuts: Vec<Arc<Cut>>,
    /// The first holds everything.
    pub scopes: Vec<Scope>,
    pub softs: Vec<Soft>,
    pub copies: Vec<Copied>,
    /// The numbers they all read.
    pub words: Vec<u32>,
    /// The items that are not all held, and the scope they are in.
    pub moving: (Range<usize>, u32),
    /// Per item, for pictures drawn side by side: the tile that its own place
    /// (its matrix, its texture) starts at. What is drawn there is the same to
    /// the last bit wherever that is. (None: all of them start at the first.)
    pub own_tiles: Vec<[u32; 2]>,
    /// How deep its scopes are.
    pub depth: u32,
}

/// Which part of the frame is drawn: a region of texels, a run of its rows of
/// tiles.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Area {
    pub origin: [i64; 2],
    pub size: [u32; 2],
}

impl Area {
    /// Texels of the frame.
    pub fn rect(&self) -> [f64; 4] {
        let ([x, y], [w, h]) = (self.origin, self.size);
        [x as f64, y as f64, (x + w as i64) as f64, (y + h as i64) as f64]
    }
}

impl Copied {
    /// The part of input `n`, which is at `r`, that is read in `want` (texels
    /// of the frame); none when that is nothing.
    pub fn of(n: usize, r: [f64; 4], want: [f64; 4]) -> Option<Copied> {
        let lo = [0, 1].map(|k| r[k].max(want[k]).floor() as i64);
        let hi = [2, 3].map(|k| r[k].min(want[k]).ceil() as i64);
        (lo[0] < hi[0] && lo[1] < hi[1]).then(|| Copied {
            input: n,
            origin: lo,
            size: [(hi[0] - lo[0]) as u32, (hi[1] - lo[1]) as u32],
        })
    }
}

/// A run of rows of tiles drawn at once.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Band {
    /// Where its data starts (words).
    pub at: usize,
    /// Rows of tiles: from, how many.
    pub first_row: usize,
    pub tile_rows: usize,
    /// Blocks of lines that move, and that hold still (after them).
    pub moving: usize,
    pub held: usize,
    /// How many times what moves is drawn at most.
    pub sets: usize,
    pub rows: usize,
    /// Words of marks a tile has: a bit for each item.
    pub words: usize,
    /// Bytes (of the entries, how many are to be zero at first).
    pub entries: u64,
    pub zeros: u64,
    pub pieces: u64,
    pub marks: u64,
    /// The same of its tiles' steps and masks (none: each texel looks at its
    /// tile's items itself).
    pub steps: u64,
    pub masks: u64,
    /// How many masks there is room for.
    pub edges: u64,
    /// Among the entries (bytes): how many threadgroups its painters run, three
    /// numbers for every [`RUN`] tiles, and those that work out masks.
    pub groups: usize,
}

impl Band {
    /// How many times [`RUN`] tiles it may have.
    pub fn runs(&self, across: usize) -> usize {
        (across * self.tile_rows).div_ceil(RUN)
    }

    /// The largest of its buffers, and all of them together.
    pub fn bytes(&self) -> (u64, u64) {
        let all = [self.entries, self.pieces, self.marks, self.steps, self.masks];
        (all.into_iter().max().unwrap_or(0), all.into_iter().sum())
    }
}

/// A scene as the kernels read it.
#[derive(Debug, Default)]
pub(super) struct Packed {
    pub words: Vec<u32>,
    pub bands: Vec<Band>,
    /// Where each band's table is (words): a place for each cut, then for each
    /// soft picture and each copied one, filled in where the GPU has them.
    tables: Vec<usize>,
    pub area: Option<Area>,
}

impl Packed {
    /// Where the tables of its bands are.
    pub fn tables(&self) -> Vec<usize> {
        self.tables.clone()
    }

    /// Where the headers of its bands say how much of a texture a texel is
    /// (of soft pictures that are one number a texel, then of the others).
    pub fn scales(&self) -> Vec<usize> {
        self.bands.iter().map(|b| b.at + 28).collect()
    }
}

/// Number of tiles that cover `n` texels.
fn tiles(n: u32) -> i64 {
    (n as i64 + TILE - 1) / TILE
}

/// Room for the pieces of a block of `lines` lines that reach `reach` in all,
/// in the tiles `t`: a line of |dx| + |dy| texels is in at most 3 tiles more
/// than it crosses the edges of, and in no more than there are on a straight
/// way through all of `t`.
fn room_for(lines: usize, reach: f32, grow: f64, t: &[i64; 4]) -> usize {
    let long = (reach as f64 * grow * 1.01 / TILE as f64).ceil() as usize;
    let way = (t[2] - t[0] + t[3] - t[1] - 1) as usize;
    long.saturating_add(3 * lines + 4).min(lines * way)
}

/// How many of the tiles `t` a block of lines goes through: `runs` runs of them,
/// which reach `reach` in all. (One in no place of the grid is in fewer than two
/// tiles more than it crosses the edges of.)
fn through(runs: u32, reach: f32, grow: f64, t: &[i64; 4]) -> u64 {
    let long = (reach as f64 * grow * 1.3 / TILE as f64).ceil() as u64;
    (long + 2 * runs as u64).min(((t[2] - t[0]) * (t[3] - t[1])) as u64)
}

/// Where the blocks of a part's lines can be, wherever the samples put it: as
/// tiles of the area (top row, bottom row, left column). None for one that
/// keeps them all.
type Spots = Option<Vec<[i32; 3]>>;

/// Whether block `k` can draw in tiles `t`: not when it is above their rows,
/// below them, or right of them. (One left of them does: how far in the shape
/// is.)
fn shows(spots: &Spots, k: usize, t: &[i64; 4]) -> bool {
    spots.as_ref().is_none_or(|v| {
        let [top, bottom, left] = v[k].map(i64::from);
        bottom >= t[1] && top < t[3] && left < t[2]
    })
}

/// Where anything shows of what lies in `scopes` (what each is, and in which:
/// one before it; the first is all): `things` says of each in which it is, and
/// where.
pub(super) fn shows_in(
    scopes: impl Iterator<Item = (u32, u32)>,
    things: impl Iterator<Item = (u32, ops::Rect)>,
) -> ops::Rect {
    shown(scopes, things)[0]
}

/// The same of each scope, with all that is in it.
fn shown(scopes: impl Iterator<Item = (u32, u32)>, things: impl Iterator<Item = (u32, ops::Rect)>) -> Vec<ops::Rect> {
    // Per scope: where what is right in it is, and its front or its matte.
    let scopes: Vec<(u32, u32)> = scopes.collect();
    let mut all = vec![(ops::EMPTY, ops::EMPTY); scopes.len()];
    let mut out = vec![ops::EMPTY; scopes.len()];
    for (s, b) in things {
        let a = &mut all[s as usize].0;
        *a = ops::union(*a, b);
    }
    for (k, &(kind, parent)) in scopes.iter().enumerate().skip(1).rev() {
        let (rest, front) = all[k];
        let b = match (kind & WANTS != 0, kind & 127) {
            // (Nothing where that isn't.)
            (true, BOTH) => front,
            (true, _) => both(rest, front),
            (false, BOTH) => ops::union(rest, front),
            (false, _) => rest,
        };
        out[k] = b;
        let into = &mut all[parent as usize];
        match kind & 127 {
            FRONT | MATTE => into.1 = ops::union(into.1, b),
            _ => into.0 = ops::union(into.0, b),
        }
    }
    out[0] = all[0].0;
    out
}

/// What is in both.
fn both(a: ops::Rect, b: ops::Rect) -> ops::Rect {
    let r = [a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])];
    if r[0] <= r[2] && r[1] <= r[3] { r } else { ops::EMPTY }
}

impl Scene {
    pub fn new(samples: usize) -> Scene {
        Scene {
            samples,
            scopes: vec![Scope {
                stops: 1,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    /// Puts numbers down for its items to read.
    pub fn put(&mut self, v: impl IntoIterator<Item = f32>) -> Data {
        let at = self.words.len() as u32;
        self.words.extend(v.into_iter().map(f32::to_bits));
        Data { at, step: 0 }
    }

    /// The same for each of `n` samples, or for all of them (`n` = 1).
    pub fn put_each(&mut self, v: Vec<f32>, n: usize) -> Data {
        let step = if n > 1 { v.len() / n } else { 0 };
        Data {
            step: step as u32,
            ..self.put(v)
        }
    }

    fn matrix(&self, d: Data, s: usize) -> [f32; 6] {
        let at = d.at as usize + s * d.step as usize;
        std::array::from_fn(|k| f32::from_bits(self.words[at + k]))
    }

    /// Whether a gradient hides all below it: none of its colors lets any
    /// through.
    fn solid(&self, i: &Item) -> bool {
        let of = |d: Data, s: usize, k: usize| f32::from_bits(self.words[d.at as usize + s * d.step as usize + k]);
        // (How much of it shows, then as the functions in lib.slang read it:
        // the colors of a gradient, the two of a checker and of noise. One
        // without a size is nowhere.)
        let whole = |s: usize| {
            let alphas = match i.what {
                What::Made(0..=2) => (1..=(of(i.paint, s, 1).round() as usize).clamp(1, 8))
                    .map(|k| 6 + 5 * k)
                    .collect(),
                What::Made(4 | 5) => vec![4, 8],
                _ => return false,
            };
            of(i.map, s, 4) != -1e9 && of(i.paint, s, 0) == 1.0 && alphas.iter().all(|k| of(i.paint, s, *k) == 1.0)
        };
        matches!(i.what, What::Made(_)) && (0..i.stops as usize).all(whole)
    }

    /// The tiles an item is looked at in: all it touches, of those the area
    /// has; a lit one's edges as far as its light reaches.
    fn touched(&self, i: &Item, area: Area) -> Option<[i64; 4]> {
        let o = area.origin.map(|v| v as f64);
        // (A little more: the GPU's numbers are coarser.)
        let b = [
            i.bounds[0] - o[0] - 0.02,
            i.bounds[1] - o[1] - 0.02,
            i.bounds[2] - o[0] + 0.02,
            i.bounds[3] - o[1] + 0.02,
        ];
        let past = match (&i.light, i.what) {
            (Some(l), _) => l.reach,
            (None, What::Hidden) => i.light.map_or(0.0, |l| l.reach),
            _ => 0.0,
        };
        let past = if i.what == What::Hidden { self.look(i) } else { past };
        let (w, h) = (area.size[0] as f64 + past, area.size[1] as f64 + past);
        // (Not a number, or nowhere near.)
        if !(b[0] < w && b[1] < h && b[2] > -past && b[3] > -past) {
            return None;
        }
        let (tw, th) = (tiles(area.size[0]), tiles(area.size[1]));
        let more = (past / TILE as f64).ceil() as i64;
        let tile =
            |v: f64, most: i64| ((v.clamp(-1e9, 1e9) / TILE as f64).floor() as i64).clamp(-more, most - 1 + more);
        Some([tile(b[0], tw), tile(b[1], th), tile(b[2], tw) + 1, tile(b[3], th) + 1])
    }

    /// Leaves out, of the tiles its items touch, those where a scope they are
    /// in shows nothing of them. (A lit one's edges are looked at from as far
    /// as its light reaches: there it stays.)
    fn show(&self, tiles_of: &mut [Option<[i64; 4]>]) {
        let tiles_of = &mut tiles_of[..self.items.len()];
        let there = self.items.iter().zip(tiles_of.iter());
        let things = there.filter_map(|(i, t)| Some((i.scope, t.as_ref()?.map(|v| v as f64))));
        let mut shows = shown(self.scopes.iter().map(|s| (s.kind, s.parent)), things);
        for k in 1..shows.len() {
            shows[k] = both(shows[k], shows[self.scopes[k].parent as usize]);
        }
        for (i, t) in self.items.iter().zip(tiles_of) {
            let [x0, y0, x1, y1] = shows[i.scope as usize];
            let far = i.light.map_or(0.0, |l| (l.reach / TILE as f64).ceil());
            *t = t.and_then(|t| {
                let seen = [x0 - far, y0 - far, x1 + far, y1 + far];
                let t = both(t.map(|v| v as f64), seen).map(|v| v as i64);
                (t[0] < t[2] && t[1] < t[3]).then_some(t)
            });
        }
    }

    /// How far the light of what reads a hidden item looks.
    fn look(&self, i: &Item) -> f64 {
        // (Written as its map, which it has no other use for.)
        i.map.at as f64
    }

    /// Where each block of a part's lines can be, when it reaches out of the
    /// area.
    fn spots(&self, i: &Item, p: &Part, area: Area) -> Spots {
        let (w, h) = (area.size[0] as f64, area.size[1] as f64);
        let edge = TILE as f64;
        let o = area.origin.map(|v| v as f64);
        let b = i.bounds;
        if b[1] - o[1] >= -edge && b[3] - o[1] <= h + edge && b[2] - o[0] <= w + edge {
            return None;
        }
        let cut = &self.cuts[p.cut as usize];
        let (mut lo, mut hi) = ([f64::MAX; 6], [f64::MIN; 6]);
        let stops = match (p.at.step, i.only) {
            (0, _) => 0..1,
            (_, Some(s)) => s as usize..s as usize + 1,
            _ => 0..i.stops as usize,
        };
        for s in stops {
            for (k, v) in self.matrix(p.at, s).iter().enumerate() {
                (lo[k], hi[k]) = (lo[k].min(*v as f64), hi[k].max(*v as f64));
            }
        }
        let tile = |v: f64| (v / TILE as f64).floor().clamp(-1e9, 1e9) as i32;
        let span = |k: usize, (x0, x1): (f64, f64)| {
            let p = [lo[k] * x0, lo[k] * x1, hi[k] * x0, hi[k] * x1];
            (
                p.iter().copied().fold(f64::MAX, f64::min),
                p.iter().copied().fold(f64::MIN, f64::max),
            )
        };
        let to = if p.goes { &self.cuts[p.cut as usize + 1] } else { cut };
        let blocks = cut.blocks.iter().zip(&to.blocks).map(|(a, b)| {
            let bb = [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])];
            let (x, y) = ((bb[0] as f64, bb[2] as f64), (bb[1] as f64, bb[3] as f64));
            let (ax, cy, bx, dy) = (span(0, x), span(2, y), span(1, x), span(3, y));
            let left = ax.0 + cy.0 + lo[4] - o[0];
            let (top, bottom) = (bx.0 + dy.0 + lo[5] - o[1], bx.1 + dy.1 + hi[5] - o[1]);
            [tile(top - 1.0), tile(bottom + 1.0), tile(left - 1.0)]
        });
        Some(blocks.collect())
    }

    /// The items that are not held, extended to whole scopes: where they are
    /// drawn for every sample. Called once all are in.
    pub fn settle(&mut self) {
        let movers = || self.items.iter().enumerate().filter(|(_, i)| !i.held);
        let (Some((first, _)), Some((last, _))) = (movers().next(), movers().next_back()) else {
            self.moving = (0..0, 0);
            return;
        };
        // The innermost scope they are all in.
        let up = |s: u32| self.scopes[s as usize].parent;
        let deep = |s: u32| self.scopes[s as usize].depth;
        let both = |mut a: u32, mut b: u32| {
            while a != b {
                match deep(a) >= deep(b) {
                    true => a = up(a),
                    false => b = up(b),
                }
            }
            a
        };
        let mut all = self.items[first].scope;
        for (_, i) in movers() {
            all = both(all, i.scope);
        }
        // (One that is another at every sample is worked out for each.)
        let mut s = all;
        while s != 0 {
            let of = &self.scopes[s as usize];
            s = of.parent;
            if of.stops > 1 {
                all = s;
            }
        }
        // (The front of a pair is no place to stop, nor the pair itself with
        // some of its front: what they come to is known only together. But one
        // that is as much of its rest as there is, however that is made up, is
        // the same for all of it at once, when its front holds still.)
        let kind = |s: u32| self.scopes[s as usize].kind & 127;
        let fronted = |s: u32| {
            movers().any(|(_, i)| {
                let mut at = i.scope;
                while at != s && up(at) != s && at != 0 {
                    at = up(at);
                }
                at != s && kind(at) == FRONT
            })
        };
        while all != 0 && matches!(kind(all), FRONT | BOTH | MATTE) {
            let even = matches!(self.scopes[all as usize].kind >> 8, COMPOSITE | MIX);
            if kind(all) == BOTH && even && !fronted(all) {
                break;
            }
            all = up(all);
        }
        // All of what is in the scopes inside it that hold some.
        let inside = |s: u32| -> Option<u32> {
            let mut s = s;
            while s != all {
                if s == 0 {
                    return None;
                }
                if up(s) == all {
                    return Some(s);
                }
                s = up(s);
            }
            None
        };
        let (mut a, mut b) = (first, last + 1);
        if let Some(s) = inside(self.items[first].scope) {
            while a > 0 && inside(self.items[a - 1].scope) == Some(s) {
                a -= 1;
            }
        }
        if let Some(s) = inside(self.items[last].scope) {
            while b < self.items.len() && inside(self.items[b].scope) == Some(s) {
                b += 1;
            }
        }
        self.moving = (a..b, all);
    }

    /// Per item of the moving run: the items its outermost scope inside the
    /// run's holds (from, past the last), itself when it is in none.
    fn holds(&self) -> Vec<[u32; 2]> {
        let (run, all) = (self.moving.0.clone(), self.moving.1);
        let mut out: Vec<[u32; 2]> = (0..self.items.len() as u32).map(|i| [i, i + 1]).collect();
        let top = |s: u32| {
            let mut s = s;
            while s != all && s != 0 && self.scopes[s as usize].parent != all {
                s = self.scopes[s as usize].parent;
            }
            if s == all { None } else { Some(s) }
        };
        let mut i = run.start;
        while i < run.end {
            let s = top(self.items[i].scope);
            let mut j = i + 1;
            while s.is_some() && j < run.end && top(self.items[j].scope) == s {
                j += 1;
            }
            for o in &mut out[i..j] {
                *o = [i as u32, j as u32];
            }
            i = j;
        }
        out
    }

    /// What is in it, for people.
    pub fn describe(&self) -> String {
        let lines: usize = self
            .parts
            .iter()
            .map(|p| self.cuts[p.cut as usize].lines.lines.len())
            .sum();
        format!(
            "{} items ({} move), {} parts of {} outlines, {lines} lines, {} scopes {} deep, {} soft, {} copied",
            self.items.len(),
            self.moving.0.len(),
            self.parts.len(),
            self.cuts.len(),
            self.scopes.len() - 1,
            self.depth,
            self.softs.len(),
            self.copies.len(),
        )
    }

    /// A number for the picture it is, laid out as `packed`, the mean of so many
    /// `samples` and cut off at `cut`: another one for another picture. (Never 0.
    /// Only for one that shows no pictures of others.)
    pub fn number(&self, packed: &Packed, samples: usize, cut: Option<ops::Rect>) -> u64 {
        // (Each step keeps apart what was apart before it.)
        let mix = |h: u64, v: u64| {
            let h = (h ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            h ^ (h >> 32)
        };
        let area = packed.area.expect("laid out");
        let all = [samples as u64, area.size[0] as u64, area.size[1] as u64].into_iter();
        let all = all.chain(area.origin.map(|v| v as u64));
        let all = all.chain(cut.into_iter().flatten().map(f64::to_bits));
        // (The words say which of these each part shows.)
        let all = all
            .chain(self.cuts.iter().map(|c| c.id))
            .chain(self.softs.iter().map(|s| s.key));
        let (two, rest) = packed.words.as_chunks::<2>();
        let two = two.iter().map(|[a, b]| u64::from(*a) << 32 | u64::from(*b));
        let all = all.chain(two).chain(rest.iter().map(|v| u64::from(*v)));
        all.fold(self.cuts.len() as u64 + 1, mix) | 1
    }

    /// Where it draws anything (texels of the frame).
    pub fn bounds(&self) -> [f64; 4] {
        self.items.iter().fold(cuts::NOWHERE, |r, i| ops::union(r, i.bounds))
    }

    /// The part of `all` it draws anything in, out to steps of a few tiles on
    /// the frame's grid; all of it when it is most of it.
    pub fn room(&self, all: Area) -> Area {
        const STEP: f64 = 4.0 * TILE as f64;
        let whole = all.rect();
        // (A texel more: the GPU's numbers are coarser.)
        let seen = |i: &Item| {
            let b = i.bounds;
            let b = [
                (b[0] - 1.0).max(whole[0]),
                (b[1] - 1.0).max(whole[1]),
                (b[2] + 1.0).min(whole[2]),
                (b[3] + 1.0).min(whole[3]),
            ];
            (b[0] < b[2] && b[1] < b[3]).then_some(b)
        };
        let scopes = self.scopes.iter().map(|s| (s.kind, s.parent));
        let b = shows_in(scopes, self.items.iter().filter_map(|i| Some((i.scope, seen(i)?))));
        let side = |k: usize| match b[k] < b[k + 2] {
            true => {
                let from = ((b[k] / STEP).floor() * STEP).max(whole[k]);
                (
                    from as i64,
                    (((b[k + 2] / STEP).ceil() * STEP).min(whole[k + 2]) - from) as u32,
                )
            }
            // (Nothing shows.)
            false => (all.origin[k], all.size[k].min(STEP as u32)),
        };
        let ((x, w), (y, h)) = (side(0), side(1));
        let texels = |[w, h]: [u32; 2]| w as u64 * h as u64;
        match texels([w, h]) * 4 <= texels(all.size) * 3 {
            true => Area {
                origin: [x, y],
                size: [w, h],
            },
            false => all,
        }
    }

    /// How many places the steps of each row's tiles take at most: `tiles_of`
    /// what each item touches, of an area of so many `[across, down]`. (A step
    /// written again counts little: far fewer are, than don't show.)
    fn places(&self, tiles_of: &[Option<[i64; 4]>], [tw, th]: [i64; 2], samples: usize) -> Vec<i64> {
        let mut out = vec![0i64; th as usize + 1];
        let mut add = |[top, bottom]: [i64; 2], n: i64| {
            out[top.clamp(0, th) as usize] += n;
            out[bottom.clamp(0, th) as usize] -= n;
        };
        // Per scope: the tiles it is in, how many its items touch, whether it is
        // gone through for each sample.
        let mut scopes = vec![([tw, th, 0, 0], 0i64, false); self.scopes.len()];
        let join = |a: &mut ([i64; 4], i64, bool), b: &([i64; 4], i64, bool)| {
            let (p, q) = (a.0, b.0);
            a.0 = [p[0].min(q[0]), p[1].min(q[1]), p[2].max(q[2]), p[3].max(q[3])];
            (a.1, a.2) = (a.1 + b.1, a.2 | b.2);
        };
        for (k, (i, t)) in self.items.iter().zip(tiles_of).enumerate() {
            let Some(t) = t else { continue };
            let t = [t[0].max(0), t[1].max(0), t[2].min(tw), t[3].min(th)];
            if t[0] >= t[2] || t[1] >= t[3] {
                continue;
            }
            let each = self.moving.0.contains(&k);
            let n = if each { samples as i64 } else { 1 };
            let step = match i.what {
                What::Soft(_) => 3,
                _ if i.light.is_some() => 2,
                _ => 1,
            };
            add([t[1], t[3]], (t[2] - t[0]) * n * step);
            join(&mut scopes[i.scope as usize], &(t, (t[2] - t[0]) * (t[3] - t[1]), each));
        }
        // (A scope comes after the one it is in. One begins and ends, and what
        // is in it may be laid by one more.)
        for k in (1..scopes.len()).rev() {
            let s = scopes[k];
            let (t, area, each) = s;
            if area == 0 {
                continue;
            }
            join(&mut scopes[self.scopes[k].parent as usize], &s);
            let rows = t[3] - t[1];
            let wide = ((area + rows - 1) / rows).min(t[2] - t[0]);
            add([t[1], t[3]], wide * if each { samples as i64 } else { 1 } * 3);
        }
        for k in 1..out.len() {
            out[k] += out[k - 1];
        }
        out
    }

    /// Laid out for the kernels, in as few bands as fit. `samples`: how many
    /// are drawn at once. `fits`: whether there is room for buffers of so many
    /// bytes (the largest, all together). `steps`: each tile's steps are worked
    /// out first.
    pub fn pack(&self, area: Area, samples: usize, fits: &dyn Fn((u64, u64)) -> bool, steps: bool) -> Packed {
        let steps = steps && samples <= STEPPED;
        let all: Vec<&Item> = self.items.iter().chain(&self.hidden).collect();
        let mut tiles_of: Vec<Option<[i64; 4]>> = all.iter().map(|i| self.touched(i, area)).collect();
        self.show(&mut tiles_of);
        let spots: Vec<Vec<Spots>> = all
            .iter()
            .zip(&tiles_of)
            .map(|(i, t)| match t {
                None => Vec::new(),
                Some(_) => self.parts[i.parts.start as usize..i.parts.end as usize]
                    .iter()
                    .map(|p| self.spots(i, p, area))
                    .collect(),
            })
            .collect();
        let look = |k: usize| {
            all[k]
                .light
                .map_or(0.0, |l| l.reach)
                .max(if all[k].what == What::Hidden {
                    self.look(all[k])
                } else {
                    0.0
                })
        };
        let looks: Vec<i64> = (0..all.len()).map(|k| (look(k) / TILE as f64).ceil() as i64).collect();
        let th = tiles(area.size[1]);
        let places = self.places(&tiles_of, [tiles(area.size[0]), th], samples);
        let mut n = 1;
        loop {
            let per = (th + n - 1) / n;
            let rows: Vec<(i64, i64)> = (0..n)
                .map(|k| (k * per, ((k + 1) * per).min(th)))
                .filter(|r| r.0 < r.1)
                .collect();
            let cut = Cutting {
                scene: self,
                all: &all,
                tiles: &tiles_of,
                spots: &spots,
                looks: &looks,
                places: &places,
                area,
                samples,
                steps,
            };
            let words: Option<Vec<usize>> = (rows.iter())
                .map(|&r| {
                    let (band, words) = cut.needs(r);
                    (n >= th || fits(band.bytes())).then_some(words)
                })
                .collect();
            if let Some(words) = words {
                // (The scene's numbers are there once, after all bands.)
                let floats: usize = words.iter().sum();
                let mut out = Packed {
                    words: Vec::with_capacity((floats + self.words.len()).next_multiple_of(4)),
                    area: Some(area),
                    ..Default::default()
                };
                for (r, words) in rows.into_iter().zip(words) {
                    let end = out.words.len() + words;
                    cut.band(r, floats, &mut out);
                    debug_assert!(out.words.len() <= end && end < out.words.len() + 64);
                    out.words.resize(end, 0);
                }
                out.words.extend_from_slice(&self.words);
                return out;
            }
            n *= 2;
        }
    }
}

/// A scene being laid out.
struct Cutting<'a> {
    scene: &'a Scene,
    /// Painted items, then the hidden ones.
    all: &'a [&'a Item],
    tiles: &'a [Option<[i64; 4]>],
    spots: &'a [Vec<Spots>],
    /// Rows of tiles its light looks past a band.
    looks: &'a [i64],
    /// How many places the steps of each row's tiles may take.
    places: &'a [i64],
    area: Area,
    samples: usize,
    steps: bool,
}

impl Cutting<'_> {
    /// The part of an item's tiles that rows `r` need.
    fn part(&self, k: usize, r: (i64, i64)) -> Option<[i64; 4]> {
        let t = self.tiles[k]?;
        let l = self.looks[k];
        let t = [t[0], t[1].max(r.0 - l), t[2], t[3].min(r.1 + l)];
        (t[1] < t[3]).then_some(t)
    }

    fn parts(&self, i: &Item) -> &[Part] {
        &self.scene.parts[i.parts.start as usize..i.parts.end as usize]
    }

    /// Room for the pieces of each block of an item that shows, by part and
    /// block.
    /// (After its number of lines, that and the tiles it goes through.)
    fn blocks(&self, k: usize, t: [i64; 4], mut f: impl FnMut(&Part, usize, usize, usize, u64)) {
        let i = self.all[k];
        for (p, spots) in self.parts(i).iter().zip(&self.spots[k]) {
            let cut = &self.scene.cuts[p.cut as usize];
            let to = if p.goes {
                &self.scene.cuts[p.cut as usize + 1]
            } else {
                cut
            };
            let len = cut.lines.lines.len();
            for (b, reach) in cut.reach.iter().enumerate() {
                if shows(spots, b, &t) {
                    let lines = (len - b * BLOCK).min(BLOCK);
                    let reach = reach.max(to.reach[b]);
                    let through = through(cut.runs[b].max(to.runs[b]), reach, p.grow, &t);
                    f(p, b, lines, room_for(lines, reach, p.grow, &t), through);
                }
            }
        }
    }

    /// Chunks of steps the tiles of a row may take, besides the first one of
    /// each list: a list goes on in another once five places or more of its last
    /// one are taken. (The same however the rows are cut into bands: a row that
    /// takes more is painted in another way, that may differ in the last bit.)
    fn chunks(&self, row: i64) -> usize {
        let lists = tiles(self.area.size[0]) as usize * (self.samples + 2);
        lists / 8 + self.places[row as usize] as usize / 5
    }

    /// Adds what it takes to work out the steps of rows `r`, whose entries it
    /// knows, in bytes: with a mask for each tile an outline goes through.
    /// (Without room for all of them none is used, and each texel looks at its
    /// tile's items itself: the same, but many times slower.)
    fn stepped(&self, r: (i64, i64), b: &mut Band) {
        if !self.steps {
            return;
        }
        let entries = b.entries / 8;
        b.edges = b.edges.min(entries).max(1024);
        let rows = (r.1 - r.0) as usize;
        let tiles = tiles(self.area.size[0]) as usize * rows;
        let chunks: usize = (r.0..r.1).map(|row| self.chunks(row)).sum();
        let places = tiles.next_multiple_of(CHUNK) + (tiles * (self.samples + 2) + chunks + 1) * CHUNK;
        b.steps = places as u64 * 16;
        b.masks = (b.edges.next_multiple_of(4) + b.edges * MASK as u64) * 4;
        b.groups = (entries as usize * 3 + 1 + rows) * 4;
        b.zeros = (b.groups + (PAINTERS * tiles.div_ceil(RUN) + 1) * 12) as u64;
        b.entries = b.zeros + (PAINTERS * tiles) as u64 * 4;
    }

    /// What rows `r` need, in bytes, and how many words their data is.
    fn needs(&self, r: (i64, i64)) -> (Band, usize) {
        let s = self.scene;
        let mut words = HEADER + s.scopes.len() * SCOPE + s.cuts.len() + s.softs.len() + s.copies.len();
        if self.steps {
            words += 2 * (r.1 - r.0) as usize;
        }
        let (mut entries, mut pieces, mut edges, mut count) = (0u64, 0u64, 0u64, 0u64);
        for (k, i) in self.all.iter().enumerate() {
            let Some(t) = self.part(k, r) else { continue };
            count += (k < s.items.len()) as u64;
            words += ITEM + (t[3] - t[1]) as usize;
            if i.parts.is_empty() {
                continue;
            }
            let n = i.sets(self.samples) as u64;
            let tiles = ((t[2] - t[0]) * (t[3] - t[1])) as u64;
            let mut there = 0;
            self.blocks(k, t, |_, _, _, room, through| {
                pieces += n * room as u64;
                there += through;
                words += BLOCK_WORDS;
            });
            entries += n * tiles;
            edges += n * there.min(tiles);
        }
        let mut b = Band {
            entries: entries * 8,
            zeros: entries * 8,
            pieces: pieces * 12,
            marks: tiles(self.area.size[0]) as u64 * (r.1 - r.0) as u64 * count.div_ceil(32).max(1) * 4,
            edges,
            ..Default::default()
        };
        self.stepped(r, &mut b);
        // (A buffer is read from a multiple of 256 bytes on.)
        (b, words.next_multiple_of(64))
    }

    /// The data of rows `r`, put at the end of `out`. The scene's numbers will be at
    /// `floats` there.
    fn band(&self, r: (i64, i64), floats: usize, out: &mut Packed) {
        let s = self.scene;
        let data = &mut out.words;
        let base = data.len();
        let here: Vec<(usize, [i64; 4])> = (0..self.all.len())
            .filter_map(|k| Some((k, self.part(k, r)?)))
            .collect();
        let painted = here.iter().take_while(|(k, _)| *k < s.items.len()).count();
        // Where each item is now.
        let mut place = vec![u32::MAX; self.all.len()];
        for (n, (k, _)) in here.iter().enumerate() {
            place[*k] = n as u32;
        }
        let n = here.len();
        let at_items = HEADER;
        let at_scopes = at_items + n * ITEM;
        let at_table = at_scopes + s.scopes.len() * SCOPE;
        let at_floats = floats - base;
        let at_softs = at_table + s.cuts.len();
        let at_blocks = at_softs + s.softs.len() + s.copies.len();
        let area = |t: &[i64; 4]| ((t[2] - t[0]) * (t[3] - t[1])) as u64;
        let mut entries = 0u64;
        data.resize(base + at_blocks, 0);
        let float = |d: Data| (at_floats as u32 + d.at, d.step);
        // (Items of the run that moves, whole scopes at once: where theirs
        // start and end among those here.)
        let holds = s.holds();
        let first_here = |k: u32| {
            place[k as usize..s.items.len()]
                .iter()
                .copied()
                .find(|p| *p != u32::MAX)
                .unwrap_or(painted as u32)
        };
        let mut rows: Vec<u32> = Vec::new();
        for (id, (k, t)) in here.iter().enumerate() {
            let i = self.all[*k];
            let (tw, th) = (t[2] - t[0], t[3] - t[1]);
            let mut w = [0u32; ITEM];
            w[0] = (t[0] as i32 as u32 & 0xffff) | (t[1] as i32 as u32) << 16;
            w[1] = tw as u32 | (th as u32) << 16;
            w[4] = i.scope;
            (w[5], w[6]) = float(i.paint);
            (w[7], w[8]) = float(i.map);
            (w[9], w[10]) = (i.own, i.stops);
            w[12] = rows.len() as u32;
            w[15] = s.own_tiles.get(*k).map_or(0, |[x, y]| x | y << 16);
            rows.extend(std::iter::repeat_n(id as u32, th as usize));
            let held = if i.held { HELD } else { 0 };
            w[3] = held
                | code(i.stops, s.samples)
                | if i.own > 0 { OWN } else { 0 }
                | match i.what {
                    What::Shape { even_odd } => SHAPE | if even_odd { EVEN_ODD } else { 0 },
                    What::Hidden => HIDDEN,
                    What::Picture(b) => PICTURE | (b as u32) << 8,
                    What::Copied(_) => SOFT,
                    What::Pin(b) => PIN | (b as u32) << 8,
                    What::PinCopied(_) => PINNED,
                    What::Moved(b) => MOVED | (b as u32) << 8,
                    What::MovedCopy(_) => SHIFTED,
                    What::Fill => FILL,
                    What::Soft(p) => SOFT | if s.softs[p as usize].single() { SINGLE } else { SMOOTH },
                    What::Made(kind) => MADE | (kind as u32) << 8 | if s.solid(i) { SOLID } else { 0 },
                };
            if let Some(only) = i.only {
                w[3] |= (only + 1) << 16;
            }
            if !i.parts.is_empty() {
                w[2] = entries as u32;
                entries += area(t) * i.sets(self.samples) as u64;
            }
            let soft = match i.what {
                What::Soft(p) => Some((p as usize, s.softs[p as usize].size)),
                What::Copied(p) | What::PinCopied(p) | What::MovedCopy(p) => {
                    Some((s.softs.len() + p as usize, s.copies[p as usize].size))
                }
                _ => None,
            };
            if let Some((p, size)) = soft {
                w[2] = (at_softs + p) as u32;
                w[11] = size[0] | size[1] << 16;
            }
            if let Some(l) = i.light {
                w[3] |= LIT;
                (w[7], w[8]) = float(l.data);
                w[11] = l.edge.map_or(id as u32, |e| place[s.items.len() + e as usize]);
                debug_assert_ne!(w[11], u32::MAX);
            }
            if let Some(x) = i.texture {
                w[3] |= TEXTURED;
                (w[9], w[10]) = float(x);
            }
            if *k < s.items.len() {
                let [a, b] = holds[*k];
                w[13] = first_here(a);
                w[14] = if b as usize >= s.items.len() {
                    painted as u32
                } else {
                    first_here(b)
                };
            }
            data[base + at_items + id * ITEM..][..ITEM].copy_from_slice(&w);
        }
        // Blocks: those that move first. (Pieces of one are a room on at the
        // next stop.)
        let mut count = [0usize; 2];
        let (mut edges, mut sets) = (0u64, 1);
        for (pass, held) in [false, true].into_iter().enumerate() {
            let mut piece = match held {
                false => 0,
                true => out.bands.last().map_or(0, |b: &Band| b.pieces),
            };
            for (id, (k, t)) in here.iter().enumerate() {
                let i = self.all[*k];
                if i.held != held || i.parts.is_empty() {
                    continue;
                }
                let rooms = i.sets(self.samples) as u64;
                sets = sets.max(rooms as usize);
                let mut there = 0;
                self.blocks(*k, *t, |p, b, lines, room, through| {
                    let mut how = lines as u32 | (b as u32) << 11;
                    if p.goes {
                        how |= GOES;
                    }
                    if p.turned {
                        how |= TURNED;
                    }
                    if p.at.step > 0 {
                        how |= EACH;
                    }
                    let (at, _) = float(p.at);
                    data.extend([id as u32, at_table as u32 + p.cut, how, piece as u32, room as u32, at]);
                    piece += room as u64 * rooms;
                    there += through;
                    count[pass] += 1;
                });
                edges += rooms * there.min(area(t));
            }
            match held {
                false => out.bands.push(Band {
                    pieces: piece,
                    ..Default::default()
                }),
                true => out.bands.last_mut().expect("just made").pieces = piece,
            }
        }
        let at_rows = data.len() - base;
        debug_assert_eq!(at_rows, at_blocks + (count[0] + count[1]) * BLOCK_WORDS);
        data.extend_from_slice(&rows);
        // Scopes. (What is in one follows its first item: that one tells it of
        // all it is in that have none yet.)
        let mut first = vec![painted as u32; s.scopes.len()];
        for (id, (k, _)) in here[..painted].iter().enumerate() {
            let mut x = self.all[*k].scope as usize;
            while first[x] == painted as u32 {
                first[x] = id as u32;
                if x == 0 {
                    break;
                }
                x = s.scopes[x].parent as usize;
            }
        }
        for (k, sc) in s.scopes.iter().enumerate() {
            let (params, step) = float(sc.params);
            let (map, map_step) = float(sc.map);
            let w = [
                sc.kind,
                sc.parent,
                sc.depth,
                params,
                step,
                map,
                map_step,
                code(sc.stops, s.samples),
                first[k],
            ];
            data[base + at_scopes + k * SCOPE..][..SCOPE].copy_from_slice(&w);
        }
        for sc in &s.scopes[1..] {
            data[base + at_scopes + sc.parent as usize * SCOPE + 7] |= match (sc.kind & 127, sc.kind >> 8) {
                (MATTE, _) => MATTED,
                (BLEND, 1..) => BLENDED,
                _ => 0,
            };
        }
        let run = &s.moving.0;
        let (first, last) = match run.is_empty() {
            true => (0, 0),
            false => (
                first_here(run.start as u32),
                if run.end >= s.items.len() {
                    painted as u32
                } else {
                    first_here(run.end as u32)
                },
            ),
        };
        let words = painted.div_ceil(32).max(1);
        let pieces = out.bands.last().expect("just made").pieces;
        let mut band = Band {
            at: base,
            first_row: r.0 as usize,
            tile_rows: (r.1 - r.0) as usize,
            moving: count[0],
            held: count[1],
            rows: rows.len(),
            words,
            entries: entries * 8,
            zeros: entries * 8,
            sets,
            pieces: pieces * 12,
            marks: tiles(self.area.size[0]) as u64 * (r.1 - r.0) as u64 * words as u64 * 4,
            edges,
            ..Default::default()
        };
        self.stepped(r, &mut band);
        // (As `stepped` counts them.)
        let mut steps = [0u32; HEADER - 16];
        if self.steps {
            let tiles = tiles(self.area.size[0]) as usize * band.tile_rows;
            let masks = band.edges as u32;
            let lists = tiles.next_multiple_of(CHUNK);
            let mut at = lists + tiles * (self.samples + 2) * CHUNK;
            let at_pools = data.len() - base;
            for row in r.0..r.1 {
                let n = self.chunks(row);
                data.extend([at as u32, n as u32]);
                at += n * CHUNK;
            }
            debug_assert_eq!((at + CHUNK) as u64 * 16, band.steps);
            steps = [
                entries as u32 * 2,
                entries as u32 * 3,
                masks,
                masks.next_multiple_of(4),
                at_pools as u32,
                self.samples as u32 + 2,
                lists as u32,
                at as u32,
                band.groups as u32 / 4,
                band.zeros as u32 / 4,
                band.runs(tiles / band.tile_rows.max(1)) as u32,
                // (Filled in later: `scales`.)
                0,
                0,
                0,
                0,
                0,
            ];
        }
        let head = [
            painted as u32,
            words as u32,
            tiles(self.area.size[0]) as u32,
            s.samples as u32,
            at_items as u32,
            at_scopes as u32,
            at_blocks as u32,
            at_rows as u32,
            rows.len() as u32,
            r.0 as u32,
            first,
            last,
            s.moving.1,
            r.1 as u32,
            self.area.origin[0] as i32 as u32,
            self.area.origin[1] as i32 as u32,
        ];
        data[base..base + head.len()].copy_from_slice(&head);
        data[base + head.len()..base + HEADER].copy_from_slice(&steps);
        *out.bands.last_mut().expect("just made") = band;
        out.tables.push(base + at_table);
    }
}
