//! Vector geometry for the GPU rasterizer: paths (SVG data, presets,
//! strokes, dashes, trims) and text (font lookup, shaping, layout).
//!
//! Everything expensive is cached: shaped lines by (font, size, text),
//! glyph outlines by (font, glyph), and final flattened segments by a hash
//! of every input (params, transform, time when animated). A static path or
//! label costs nothing per frame; an animated one re-flattens only.

use crate::drape::{Cloth, Drape};
use crate::{Affine, GeomError, stroke, text};
use kurbo::{BezPath, ParamCurve, ParamCurveArclen, PathEl, Point, Rect, Shape, Vec2};
use std::collections::HashMap;
use std::hash::{BuildHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use ultrafast_graph::{Format, Node, Nums, Param};
use unicode_script::{Script, UnicodeScript};

/// Flattened geometry ready for upload: per segment two float4s,
/// (x0, y0, x1, y1) and (weight, color group, 0, 0), in output pixels.
#[derive(Debug, Clone, Default)]
pub struct Geometry {
    pub segments: Vec<f32>,
    /// Bounds in output pixels (min x, min y, max x, max y).
    pub bounds: [f32; 4],
    /// Colors of the segment groups, composited in order (each over the
    /// ones before): linear straight-alpha, or None for the node's own
    /// color. Empty means one group in the node's color.
    pub groups: Vec<Option<[f32; 4]>>,
    /// Color glyphs (emoji) drawn from their bitmaps over the groups.
    pub images: Vec<GlyphImage>,
    /// A text's glyph units laid out: what its `reveal` counts (0 for
    /// paths).
    pub units: usize,
    /// The bounds of each [`BLOCK`] lines in turn (the last may have fewer),
    /// as [`Geometry::bounds`]: where whole blocks can be passed over. Empty
    /// unless the lines were put in place from a [`Cut`].
    pub blocks: Vec<[f32; 4]>,
}

/// How many lines a block of [`Geometry::blocks`] has.
pub const BLOCK: usize = 64;

/// A color glyph's bitmap (an sbix or CBDT strike): linear premultiplied
/// RGBA as half floats, row-major from the top.
pub struct GlyphBitmap {
    /// Identifies the bitmap (face, glyph, strike) for GPU caches.
    pub key: u64,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u16>,
    /// Where it sits in font units: left, bottom, width, height (y up).
    pub place: [f64; 4],
}

impl std::fmt::Debug for GlyphBitmap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "GlyphBitmap({:x}, {}x{})", self.key, self.width, self.height)
    }
}

/// A color glyph placed in the output.
#[derive(Clone, Debug)]
pub struct GlyphImage {
    pub bitmap: Arc<GlyphBitmap>,
    /// Maps the bitmap's unit square (u right, v down) to output pixels.
    pub xf: [f64; 6],
    /// Coverage weight (reveal, per-glyph opacity).
    pub weight: f32,
}

impl Geometry {
    pub fn count(&self) -> usize {
        self.segments.len() / 8
    }

    fn push(&mut self, a: Point, b: Point, w: f32, group: u32) {
        if a == b {
            return;
        }
        self.segments.extend([
            a.x as f32,
            a.y as f32,
            b.x as f32,
            b.y as f32,
            w,
            group as f32,
            0.0,
            0.0,
        ]);
        for p in [a, b] {
            self.bounds[0] = self.bounds[0].min(p.x as f32);
            self.bounds[1] = self.bounds[1].min(p.y as f32);
            self.bounds[2] = self.bounds[2].max(p.x as f32);
            self.bounds[3] = self.bounds[3].max(p.y as f32);
        }
    }

    fn empty() -> Self {
        Geometry {
            segments: Vec::new(),
            bounds: [f32::MAX, f32::MAX, f32::MIN, f32::MIN],
            groups: Vec::new(),
            images: Vec::new(),
            units: 0,
            blocks: Vec::new(),
        }
    }

    /// Adds a color glyph, growing the bounds by its corners.
    fn push_image(&mut self, im: GlyphImage) {
        let m = im.xf;
        for (u, v) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
            let x = (m[0] * u + m[2] * v + m[4]) as f32;
            let y = (m[1] * u + m[3] * v + m[5]) as f32;
            self.bounds[0] = self.bounds[0].min(x);
            self.bounds[1] = self.bounds[1].min(y);
            self.bounds[2] = self.bounds[2].max(x);
            self.bounds[3] = self.bounds[3].max(y);
        }
        self.images.push(im);
    }

    /// Whether there is nothing to draw.
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty() && self.images.is_empty()
    }
}

/// Flattening tolerance in output pixels.
const TOLERANCE: f64 = 0.1;

/// How far from its curve a line of a [`Cut`] may be, about. (Curves are
/// halved, so their lines are all about that far off, and all on one side:
/// at any size they show no more than lines spread evenly at [`TOLERANCE`].)
pub(crate) const CUT: f64 = TOLERANCE * 0.4;

/// The outline of a layer at no size and no place of its own. What it looks
/// like at a size is [`Outline::cut`], and where that goes is
/// [`Cut::placed`]: neither depends on what was drawn before.
#[derive(Debug, Clone, Default)]
pub struct Outline {
    /// Filled paths with curves, their weights and their color groups.
    paths: Vec<(BezPath, f32, u32)>,
    /// Or the lines of one without any: the same at every size.
    straight: Option<Arc<Runs>>,
    /// As [`Geometry::groups`].
    groups: Vec<Option<[f32; 4]>>,
    images: Vec<GlyphImage>,
    units: usize,
    /// The largest of its numbers.
    reach: f64,
}

impl Outline {
    fn new(paths: Vec<(BezPath, f32, u32)>) -> Outline {
        let reach = paths.iter().map(|p| reach(&p.0)).fold(0.0, f64::max);
        match paths.iter().all(|p| is_straight(&p.0)) {
            true => Outline {
                straight: Some(Arc::new(Runs::of(&paths, 1.0, usize::MAX))),
                reach,
                ..Default::default()
            },
            false => Outline {
                paths,
                reach,
                ..Default::default()
            },
        }
    }

    /// The [`size_step`] above which it is too large to draw.
    pub fn top_step(&self) -> i32 {
        top_step(self.reach)
    }

    /// The largest of its numbers (see [`placed_within`]).
    pub fn reach(&self) -> f64 {
        self.reach
    }

    /// A text's glyph units laid out (see [`Geometry::units`]).
    pub fn units(&self) -> usize {
        self.units
    }

    /// Whether what it shows depends on the size it is seen at (color glyphs
    /// are bitmaps, picked by size).
    pub fn has_images(&self) -> bool {
        !self.images.is_empty()
    }

    /// Whether it is the same lines at every size.
    pub fn is_straight(&self) -> bool {
        self.straight.is_some()
    }

    /// Cut into lines fine enough where it is seen at `size` (texels per
    /// unit), so that what changes with the size changes smoothly. It ends
    /// once curves come to `most` lines.
    pub fn cut(self: &Arc<Outline>, size: f64, most: usize) -> Cut {
        Cut {
            outline: self.clone(),
            lines: match &self.straight {
                Some(lines) => lines.clone(),
                None => Arc::new(Runs::of(&self.paths, size, most)),
            },
        }
    }
}

/// Lines end to end.
#[derive(Debug, Default)]
struct Runs {
    points: Vec<[f64; 2]>,
    /// How many of the points each has, its weight and its color group.
    runs: Vec<(u32, f32, u32)>,
}

impl Runs {
    fn of(paths: &[(BezPath, f32, u32)], size: f64, most: usize) -> Runs {
        let mut r = Runs::default();
        let mut left = most;
        for (path, weight, group) in paths {
            let mut new = true;
            let made = cut_lines(path, size, left, &mut |a, b| {
                if new || r.points.last() != Some(&[a.x, a.y]) {
                    r.runs.push((1, *weight, *group));
                    r.points.push([a.x, a.y]);
                    new = false;
                }
                r.runs.last_mut().expect("just begun").0 += 1;
                r.points.push([b.x, b.y]);
            });
            left = left.saturating_sub(made);
            if left == 0 {
                break;
            }
        }
        r.points.shrink_to_fit();
        r
    }
}

/// An [`Outline`] cut into straight lines for a size.
#[derive(Debug, Clone, Default)]
pub struct Cut {
    outline: Arc<Outline>,
    lines: Arc<Runs>,
}

impl Cut {
    /// How many lines it is.
    pub fn count(&self) -> usize {
        self.lines.points.len() - self.lines.runs.len()
    }

    /// The lines put where `m` maps them to, in output pixels, with the
    /// bounds of each [`BLOCK`] of them.
    pub fn placed(&self, m: &Affine) -> Geometry {
        let mut g = Geometry::empty();
        let count = self.count();
        g.segments.reserve_exact(count * 8);
        g.blocks.reserve_exact(count.div_ceil(BLOCK));
        let [a, b, c, d, e, f] = m.0;
        let at = |p: &[f64; 2]| Point::new(a * p[0] + c * p[1] + e, b * p[0] + d * p[1] + f);
        // (Each point is put in place once, and its numbers made f32 once: a
        // line from a point to the same point is left out, as `push` does.)
        // (The even lines of a block and the odd ones are bounded apart, so
        // that a line waits on the bounds of the one two before it.)
        let (mut block, mut odd) = (EMPTY_BOUNDS, EMPTY_BOUNDS);
        let mut filled = 0;
        let mut rest = &self.lines.points[..];
        for &(n, weight, group) in &self.lines.runs {
            let (run, after) = rest.split_at(n as usize);
            rest = after;
            let mut last = at(&run[0]);
            let mut from = [last.x as f32, last.y as f32];
            for p in &run[1..] {
                let next = at(p);
                let to = [next.x as f32, next.y as f32];
                if next != last {
                    g.segments
                        .extend_from_slice(&[from[0], from[1], to[0], to[1], weight, group as f32, 0.0, 0.0]);
                    match filled & 1 {
                        0 => grow_by(&mut block, from, to),
                        _ => grow_by(&mut odd, from, to),
                    }
                    filled += 1;
                    if filled == BLOCK {
                        g.blocks.push(joined(block, odd));
                        (block, odd, filled) = (EMPTY_BOUNDS, EMPTY_BOUNDS, 0);
                    }
                }
                last = next;
                from = to;
            }
        }
        if filled > 0 {
            g.blocks.push(joined(block, odd));
        }
        for b in &g.blocks {
            g.bounds = joined(g.bounds, *b);
        }
        g.groups = self.outline.groups.clone();
        g.units = self.outline.units;
        for im in &self.outline.images {
            let mut im = im.clone();
            im.xf = m.mul(Affine(im.xf)).0;
            g.push_image(im);
        }
        g
    }
}

/// Bounds with nothing in them (see [`Geometry::bounds`]).
const EMPTY_BOUNDS: [f32; 4] = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];

/// Bounds grown to take in both ends of a line: the ends are compared first,
/// so a line waits on the bounds the one before it left only once. (Its
/// numbers are never NaN: what is too large to draw is refused before it is
/// put in place.)
#[inline(always)]
fn grow_by(b: &mut [f32; 4], p: [f32; 2], q: [f32; 2]) {
    let lo = [
        if p[0] < q[0] { p[0] } else { q[0] },
        if p[1] < q[1] { p[1] } else { q[1] },
    ];
    let hi = [
        if p[0] > q[0] { p[0] } else { q[0] },
        if p[1] > q[1] { p[1] } else { q[1] },
    ];
    b[0] = if lo[0] < b[0] { lo[0] } else { b[0] };
    b[1] = if lo[1] < b[1] { lo[1] } else { b[1] };
    b[2] = if hi[0] > b[2] { hi[0] } else { b[2] };
    b[3] = if hi[1] > b[3] { hi[1] } else { b[3] };
}

/// Bounds that take in two bounds (either may have nothing in it).
#[inline(always)]
fn joined(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        if b[0] < a[0] { b[0] } else { a[0] },
        if b[1] < a[1] { b[1] } else { a[1] },
        if b[2] > a[2] { b[2] } else { a[2] },
        if b[3] > a[3] { b[3] } else { a[3] },
    ]
}

/// Whether a path has no curves.
fn is_straight(path: &BezPath) -> bool {
    !path
        .elements()
        .iter()
        .any(|e| matches!(e, PathEl::QuadTo(..) | PathEl::CurveTo(..)))
}

/// How finely the size a layer is seen at is told apart: so many steps to
/// the octave. (Between two steps an outline moves by less than a hundredth
/// of a pixel, and a turn, which is off by some billionths, stays in its
/// step.)
const SIZE_STEPS: f64 = 64.0;

/// The step of sizes that `stretch` (texels per unit) is in: pure in
/// `stretch`, whatever was drawn before.
pub fn size_step(stretch: f64) -> i32 {
    (stretch.log2() * SIZE_STEPS)
        .round()
        .clamp(-12.0 * SIZE_STEPS, 30.0 * SIZE_STEPS) as i32
}

/// The size of a [`size_step`].
pub fn size_of(step: i32) -> f64 {
    2f64.powf(step as f64 / SIZE_STEPS)
}

/// The box that all points of a path are in (its control points, too).
fn bounds(path: &BezPath) -> Option<Rect> {
    let mut all: Option<Rect> = None;
    let mut add = |p: Point| all = Some(all.map_or(Rect::from_points(p, p), |b| b.union_pt(p)));
    for el in path.elements() {
        match *el {
            PathEl::MoveTo(a) | PathEl::LineTo(a) => add(a),
            PathEl::QuadTo(a, b) => [a, b].into_iter().for_each(&mut add),
            PathEl::CurveTo(a, b, c) => [a, b, c].into_iter().for_each(&mut add),
            PathEl::ClosePath => {}
        }
    }
    all.filter(|b| b.is_finite())
}

/// The largest of a path's numbers (infinite if one isn't a number).
pub fn reach(path: &BezPath) -> f64 {
    // (Without a branch for each number: one that is infinite or not a number
    // is noted, and the largest of the others kept.)
    let (mut most, mut finite) = (0.0f64, true);
    let mut far = |p: Point| {
        let (x, y) = (p.x.abs(), p.y.abs());
        finite &= x <= f64::MAX && y <= f64::MAX;
        most = if x > most { x } else { most };
        most = if y > most { y } else { most };
    };
    for el in path.elements() {
        match *el {
            PathEl::MoveTo(a) | PathEl::LineTo(a) => far(a),
            PathEl::QuadTo(a, b) => {
                far(a);
                far(b);
            }
            PathEl::CurveTo(a, b, c) => {
                far(a);
                far(b);
                far(c);
            }
            PathEl::ClosePath => {}
        }
    }
    match finite {
        true => most,
        false => f64::INFINITY,
    }
}

/// The [`size_step`] above which an outline whose largest number is `reach`
/// is too large to draw ([`LARGEST`]).
pub fn top_step(reach: f64) -> i32 {
    match reach {
        r if !r.is_finite() => i32::MIN,
        r if r <= 0.0 => i32::MAX,
        r => size_step(LARGEST / r),
    }
}

/// Which half octave a [`size_step`] is in, from which a color glyph's bitmap
/// is picked: never smaller than it needs.
pub fn strike_step(step: i32) -> i32 {
    (step + 31).div_euclid(32)
}

/// The size of a [`strike_step`].
pub fn strike_size(strike: i32) -> f64 {
    2f64.powf(strike as f64 / 2.0)
}

/// How often a curve is halved at most: one that bends around five billion
/// pixels needs that.
pub(crate) const MOST_HALVINGS: u32 = 18;

/// Cuts `path` into closed contours of straight lines where it is seen at
/// `size` texels per unit (fills need every subpath closed, whether or not
/// the data closes it). Nothing jumps as the size changes: a curve is halved
/// where it bends too much for a line, its halves again, and the point they
/// meet at comes out of the middle of the line it splits, the closer to the
/// curve the larger it is. The lines stay within about [`CUT`] of the
/// curve. It ends once they are `most` or more; how many they are.
fn cut_lines(path: &BezPath, size: f64, most: usize, line: &mut impl FnMut(Point, Point)) -> usize {
    let mut made = 0;
    let mut line = |a: Point, b: Point| {
        if a != b {
            made += 1;
            line(a, b);
        }
        made
    };
    let mut start = Point::ZERO;
    let mut last = Point::ZERO;
    let mut open = false;
    for el in path.iter() {
        let mut so_far = 0;
        match el {
            PathEl::MoveTo(p) => {
                if open {
                    so_far = line(last, start);
                }
                start = p;
                last = p;
                open = true;
            }
            PathEl::LineTo(p) => {
                so_far = line(last, p);
                last = p;
            }
            PathEl::QuadTo(a, p) => {
                cut_curve([last, a, a, p], true, size, None, &mut |_, a, b| so_far = line(a, b));
                last = p;
            }
            PathEl::CurveTo(a, b, p) => {
                cut_curve([last, a, b, p], false, size, None, &mut |_, a, b| so_far = line(a, b));
                last = p;
            }
            PathEl::ClosePath => {
                so_far = line(last, start);
                last = start;
                open = false;
            }
        }
        if so_far >= most {
            return so_far;
        }
    }
    match open {
        true => line(last, start),
        false => made,
    }
}

/// Cuts `path` as [`cut_lines`] does where only what is in `seen` is looked at:
/// what goes along outside of that is one line for as long as it stays on one side
/// of it, so it goes around everything in there as before.
fn cut_seen(path: &BezPath, size: f64, most: usize, seen: Rect, lines: &mut Vec<[Point; 2]>) {
    let mut c = Outside {
        size,
        seen,
        near: seen.inflate(seen.width() + 1.0 / size, seen.height() + 1.0 / size),
        lines,
        first: true,
        head: None,
        along: None,
    };
    let (mut start, mut last) = (Point::ZERO, Point::ZERO);
    for el in path.iter() {
        match el {
            PathEl::MoveTo(p) => {
                c.close(last, start);
                (start, last) = (p, p);
            }
            PathEl::LineTo(p) => {
                c.piece([last, last, p, p], None);
                last = p;
            }
            PathEl::QuadTo(a, p) => {
                c.piece([last, a, a, p], Some(true));
                last = p;
            }
            PathEl::CurveTo(a, b, p) => {
                c.piece([last, a, b, p], Some(false));
                last = p;
            }
            PathEl::ClosePath => {
                c.close(last, start);
                last = start;
            }
        }
        if c.lines.len() >= most {
            return;
        }
    }
    c.close(last, start);
}

/// Cuts contours that are mostly out of what is seen of them.
struct Outside<'a> {
    size: f64,
    seen: Rect,
    /// What is farther out than this may as well be at its edge.
    near: Rect,
    lines: &'a mut Vec<[Point; 2]>,
    /// Nothing of the contour is drawn yet.
    first: bool,
    /// What it went along outside at its start: that is drawn last.
    head: Option<Along>,
    /// What it goes along outside now.
    along: Option<Along>,
}

/// A part of a contour that stays on one side of what is seen (or on two: a bit
/// for each).
#[derive(Clone, Copy)]
struct Along {
    from: Point,
    to: Point,
    on: u8,
}

impl Outside<'_> {
    /// A line, or a curve that is a quadratic or not.
    fn piece(&mut self, p: [Point; 4], curve: Option<bool>) {
        let on = sides_of(p, &self.seen);
        if let Some(a) = &mut self.along
            && a.on & on != 0
        {
            (a.to, a.on) = (p[3], a.on & on);
            return;
        }
        let from = match self.along.is_some() && on != 0 {
            true => self.pull(p[0]),
            false => p[0],
        };
        if let Some(a) = self.along.take() {
            let a = Along { to: from, ..a };
            match self.first {
                true => self.head = Some(a),
                false => self.line(a.from, a.to),
            }
            self.first = false;
        }
        match (on, curve) {
            (0, None) => self.line(p[0], p[3]),
            (0, Some(quad)) => {
                let lines = &mut *self.lines;
                cut_curve(p, quad, self.size, Some(self.seen), &mut |_, a, b| lines.push([a, b]));
            }
            _ => {
                self.along = Some(Along { from, to: p[3], on });
                return;
            }
        }
        self.first = false;
    }

    /// Ends a contour that is at `last` now where it started.
    fn close(&mut self, last: Point, start: Point) {
        if last != start {
            self.piece([last, last, start, start], None);
        }
        match (self.head.take(), self.along.take()) {
            // (Not all the way around on one side.)
            (Some(a), Some(b)) if a.on & b.on != 0 => self.line(b.from, a.to),
            (Some(a), Some(b)) => {
                let corner = self.pull(start);
                self.line(b.from, corner);
                self.line(corner, a.to);
            }
            (Some(a), None) | (None, Some(a)) => self.line(a.from, a.to),
            (None, None) => {}
        }
        self.first = true;
    }

    fn line(&mut self, a: Point, b: Point) {
        if a != b {
            self.lines.push([a, b]);
        }
    }

    /// Where what is between two parts outside may as well be: on the same sides,
    /// not far out.
    fn pull(&self, p: Point) -> Point {
        let r = &self.near;
        Point::new(p.x.clamp(r.x0, r.x1), p.y.clamp(r.y0, r.y1))
    }
}

/// The sides of `seen` that all of these points are out of it on (a bit for each);
/// 0 when what is between them may be in there.
fn sides_of(points: impl IntoIterator<Item = Point>, seen: &Rect) -> u8 {
    points.into_iter().fold(15, |on, p| {
        let of = [p.x < seen.x0, p.x > seen.x1, p.y < seen.y0, p.y > seen.y1];
        on & of.iter().enumerate().fold(0, |b, (k, out)| b | u8::from(*out) << k)
    })
}

/// The lines of one curve at `size`, and which part of it each stands for: a
/// cubic, or with `quad` a quadratic (its one control point twice). What isn't in
/// `seen` is not cut finely.
fn cut_curve(p: [Point; 4], quad: bool, size: f64, seen: Option<Rect>, line: &mut impl FnMut([f64; 2], Point, Point)) {
    cut_curves([Curve::new(p, quad)], size, seen, &mut |on, [a], [b]| line(on, a, b));
}

/// The lines of some curves at `size`, as many of each, and which part of them
/// each stands for. Where one of them has to be halved, all are; what needn't
/// be is halved in the middle of its line, so each comes to the same outline as
/// by itself.
fn cut_curves<const N: usize>(
    of: [Curve; N],
    size: f64,
    seen: Option<Rect>,
    line: &mut impl FnMut([f64; 2], [Point; N], [Point; N]),
) {
    let start = std::array::from_fn(|k| (of[k].p[0], of[k].bent(0.0)));
    let end = std::array::from_fn(|k| (of[k].p[3], of[k].bent(1.0)));
    let scale = size / (8.0 * CUT);
    Halves { of, scale, seen, line }.cut((0.0, start), (1.0, end), 0);
}

/// A curve: a cubic, or a quadratic (its one control point twice).
#[derive(Clone, Copy)]
pub(crate) struct Curve {
    p: [Point; 4],
    quad: bool,
    /// Its second derivative at its start and its end: in between, it changes
    /// evenly.
    pub(crate) bend: [Vec2; 2],
}

impl Curve {
    pub(crate) fn new(p: [Point; 4], quad: bool) -> Curve {
        let second = |a: Point, b: Point, c: Point| (a.to_vec2() + c.to_vec2()) - b.to_vec2() * 2.0;
        let bend = match quad {
            true => [second(p[0], p[1], p[3]) * 2.0; 2],
            false => [second(p[0], p[1], p[2]) * 6.0, second(p[1], p[2], p[3]) * 6.0],
        };
        Curve { p, quad, bend }
    }

    fn at(&self, t: f64) -> Point {
        let s = 1.0 - t;
        let [a, b, c, d] = self.p.map(Point::to_vec2);
        match self.quad {
            true => (a * (s * s) + b * (2.0 * s * t) + d * (t * t)).to_point(),
            false => (a * (s * s * s) + b * (3.0 * s * s * t) + c * (3.0 * s * t * t) + d * (t * t * t)).to_point(),
        }
    }

    /// How much it bends there.
    fn bent(&self, t: f64) -> f64 {
        match t {
            0.0 => self.bend[0].hypot(),
            1.0 => self.bend[1].hypot(),
            t => self.bend[0].lerp(self.bend[1], t).hypot(),
        }
    }
}

/// Curves being cut.
struct Halves<'a, const N: usize, F> {
    of: [Curve; N],
    /// Times a bend and the square of a step: how far a line over that step
    /// is off the curve, in tolerances.
    scale: f64,
    /// What isn't in here needn't be cut finely.
    seen: Option<Rect>,
    line: &'a mut F,
}

/// Where on each curve something is, and how much that bends there.
type Places<const N: usize> = [(Point, f64); N];

impl<const N: usize, F: FnMut([f64; 2], [Point; N], [Point; N])> Halves<'_, N, F> {
    /// The lines from one place to another: which part of the curves they are,
    /// where the lines meet there, and how much the curves bend there.
    fn cut(&mut self, from: (f64, Places<N>), to: (f64, Places<N>), depth: u32) {
        let step = to.0 - from.0;
        let off: [f64; N] = std::array::from_fn(|k| from.1[k].1.max(to.1[k].1) * step * step * self.scale);
        // (Not a number: no halves.)
        if !off.iter().any(|off| *off > 1.0) || depth == MOST_HALVINGS || self.is_away(&from.1, &to.1, &off) {
            (self.line)([from.0, to.0], from.1.map(|p| p.0), to.1.map(|p| p.0));
            return;
        }
        let t = 0.5 * (from.0 + to.0);
        let mid = std::array::from_fn(|k| {
            let middle = from.1[k].0.midpoint(to.1[k].0);
            (middle + (self.of[k].at(t) - middle) * grown(off[k]), self.of[k].bent(t))
        });
        self.cut(from, (t, mid), depth + 1);
        self.cut((t, mid), to, depth + 1);
    }

    /// Whether nothing of the curves between two places, which a line is so far
    /// `off` (in tolerances), is where it is seen.
    fn is_away(&self, from: &Places<N>, to: &Places<N>, off: &[f64; N]) -> bool {
        self.seen.is_some_and(|seen| {
            (0..N).all(|k| {
                // (Both ends may be off the curve themselves.)
                let far = (off[k] + 2.0) / (8.0 * self.scale);
                sides_of([from[k].0, to[k].0], &seen.inflate(far, far)) != 0
            })
        })
    }
}

/// Where the halves of a curve meet that a line is `off` (in tolerances): from 0,
/// in the middle of the line, to 1, on the curve, which it is on before either
/// half is halved itself.
pub(crate) fn grown(off: f64) -> f64 {
    match off {
        off if off <= 1.0 => 0.0,
        off if off < 4.0 => off.log2() * 0.5,
        _ => 1.0,
    }
}

/// The largest number a drawing may hold, in px. (A picture has some ten
/// thousand: nothing beyond it is seen, and cutting a curve that is so long
/// comes to no end.)
pub const LARGEST: f64 = 1e9;

/// Whether an outline whose largest number is `reach` keeps its numbers within
/// [`LARGEST`] where `m` puts it. (Worked out from that number alone, so never
/// less than what any of its points placed comes to: it refuses all that a
/// look at each placed point would, and at most a little more.)
pub fn placed_within(reach: f64, m: &Affine) -> bool {
    let [a, b, c, d, e, f] = m.0;
    let x = (a.abs() + c.abs()) * reach + e.abs();
    let y = (b.abs() + d.abs()) * reach + f.abs();
    x <= LARGEST && y <= LARGEST
}

/// The most lines that any one drawing comes to, in any film.
pub const MOST_EVER: usize = 32_000_000;

/// The most lines that an outline is cut to where its lines are worked with
/// one by one (letters along it, rough edges, cloth, particles).
pub const MOST_EDGE: usize = 1_000_000;

/// An outline that isn't drawn: it would come to more lines than it may, or
/// one of its numbers is too large (or isn't one).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Endless;

/// How many lines `path` comes to when it is cut to `tolerance`, or somewhat
/// more: worked out from its control points, without cutting it. Infinite if one
/// of its numbers is too large to draw, or isn't one.
pub fn lines_of(path: &BezPath, tolerance: f64) -> f64 {
    let drawn = |p: Point| p.x.abs() <= LARGEST && p.y.abs() <= LARGEST;
    // (How far a curve is from a line goes with its second differences. What
    // cuts it keeps a tenth of the tolerance for making it of simpler curves.)
    let bends = |a: Point, b: Point, c: Point| (a.to_vec2() - 2.0 * b.to_vec2() + c.to_vec2()).hypot();
    let lines_for = |far: f64| (far / (0.9 * tolerance)).sqrt().ceil().max(1.0);
    let mut lines = 0.0;
    let (mut at, mut start) = (Point::ZERO, Point::ZERO);
    for el in path.elements() {
        let (end, cut) = match *el {
            PathEl::MoveTo(p) => {
                start = p;
                (p, 0.0)
            }
            PathEl::LineTo(p) => (p, 1.0),
            PathEl::QuadTo(a, b) => {
                if !drawn(a) {
                    return f64::INFINITY;
                }
                (b, lines_for(0.25 * bends(at, a, b)))
            }
            PathEl::CurveTo(a, b, c) => {
                if !drawn(a) || !drawn(b) {
                    return f64::INFINITY;
                }
                let far = bends(at, a, b).max(bends(a, b, c));
                (c, lines_for(0.75 * far))
            }
            PathEl::ClosePath => (start, 1.0),
        };
        if !drawn(end) {
            return f64::INFINITY;
        }
        lines += cut;
        at = end;
    }
    lines
}

/// Whether `path`, cut to `tolerance`, comes to no more than `room` lines:
/// looked at before it is cut, as cutting it is what would take the memory and
/// the time.
pub fn fits(path: &BezPath, tolerance: f64, room: usize) -> Result<(), Endless> {
    match lines_of(path, tolerance) <= room as f64 {
        true => Ok(()),
        false => Err(Endless),
    }
}

/// Why path data is no path.
#[derive(Debug, Clone, PartialEq)]
pub enum PathTrouble {
    /// One of its numbers is too large to draw.
    Endless,
    /// It isn't path data.
    Invalid(String),
}

/// What was made of some data last, by a keyed hash of all of it: other data
/// can't pass for it, as the key is new in every program.
struct Made<T> {
    key: std::hash::RandomState,
    /// And how many points all of it has.
    all: Mutex<(HashMap<u64, T>, usize)>,
}

impl<T> Default for Made<T> {
    fn default() -> Self {
        Made {
            key: Default::default(),
            all: Default::default(),
        }
    }
}

impl<T: Clone> Made<T> {
    /// How many points are remembered (of 16 to 56 bytes: some 30 MB at most),
    /// and of how much data, before it starts again.
    const POINTS: usize = 1 << 19;
    const MOST: usize = 1 << 17;

    fn all(&self) -> std::sync::MutexGuard<'_, (HashMap<u64, T>, usize)> {
        self.all.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn get(&self, key: u64) -> Option<T> {
        self.all().0.get(&key).cloned()
    }

    /// Remembers `v`, which has so many points (unless that is a lot).
    fn keep(&self, key: u64, v: T, points: usize) {
        if points > Self::POINTS / 4 {
            return;
        }
        let mut all = self.all();
        if all.1 + points > Self::POINTS || all.0.len() >= Self::MOST {
            *all = Default::default();
        }
        all.1 += points;
        all.0.insert(key, v);
    }
}

/// Path data as a path. (Its numbers are looked at before it is read: an arc
/// becomes curves as it is, as many as its radius asks for, and one of 1e48 is
/// a hundred million of them.)
///
/// A film reads the same path data again on every frame, and an outline that
/// changes during the shutter at every sample, so what was read last is
/// remembered.
pub fn read_path(d: &str) -> Result<BezPath, PathTrouble> {
    /// Shorter data is as quick to read as to look up.
    const SHORT: usize = 64;
    // (None: it is too large.)
    static READ: LazyLock<Made<Option<Arc<BezPath>>>> = LazyLock::new(Default::default);
    let read = || match ultrafast_graph::path_text::beyond(d, LARGEST) {
        true => Err(PathTrouble::Endless),
        false => BezPath::from_svg(d).map_err(|e| PathTrouble::Invalid(e.to_string())),
    };
    if d.len() < SHORT {
        return read();
    }
    let key = READ.key.hash_one(d);
    if let Some(path) = READ.get(key) {
        return path.map_or(Err(PathTrouble::Endless), |p| Ok(BezPath::clone(&p)));
    }
    let path = read();
    match &path {
        Ok(p) => READ.keep(key, Some(Arc::new(p.clone())), p.elements().len()),
        Err(PathTrouble::Endless) => READ.keep(key, None, 0),
        Err(PathTrouble::Invalid(_)) => {}
    }
    path
}

/// How many lines a drawing made on this thread may come to.
fn may_come_to() -> usize {
    MOST_LINES.get().min(MOST_EVER)
}

thread_local! {
    static MOST_LINES: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

/// The most lines that one drawing made on this thread comes to from here on:
/// it ends there. (A curve is more lines the larger it is drawn. Whoever asks
/// for a limit has to see whether a drawing is that long.)
pub fn most_lines(most: usize) {
    MOST_LINES.set(most);
}

/// Appends `path` (already in output space) as closed contours: fills need
/// every subpath closed, whether or not the data closes it.
fn flatten_closed(path: &BezPath, weight: f32, group: u32, out: &mut Geometry) -> Result<(), Endless> {
    fits(path, TOLERANCE, may_come_to().saturating_sub(out.count()))?;
    let mut start = Point::ZERO;
    let mut last = Point::ZERO;
    let mut open = false;
    let most = MOST_LINES.get().saturating_mul(8);
    kurbo::flatten(path.iter(), TOLERANCE, |el| match el {
        _ if out.segments.len() >= most => {}
        PathEl::MoveTo(p) => {
            if open {
                out.push(last, start, weight, group);
            }
            start = p;
            last = p;
            open = true;
        }
        PathEl::LineTo(p) => {
            out.push(last, p, weight, group);
            last = p;
        }
        PathEl::ClosePath => {
            out.push(last, start, weight, group);
            last = start;
            open = false;
        }
        _ => {}
    });
    if open {
        out.push(last, start, weight, group);
    }
    Ok(())
}

pub struct Fonts {
    db: Option<fontdb::Database>,
    data: HashMap<fontdb::ID, (Arc<Vec<u8>>, u32)>,
    /// Font files opened by their path, with the faces in each.
    files: HashMap<PathBuf, Vec<fontdb::ID>>,
    /// Faces of font files and of families that were fetched (any other was
    /// installed, or came with ultrafast).
    later: HashMap<fontdb::ID, Later>,
    shaped: crate::lru::Lru<u64, Arc<ShapedLine>>,
    /// Outlines by face, glyph and variation-instance hash.
    glyphs: crate::lru::Lru<(fontdb::ID, u16, u64), Arc<BezPath>>,
    /// Whether a face has a glyph for a character, and which face stands in
    /// for characters the requested one lacks.
    covers: HashMap<(fontdb::ID, char), bool>,
    fallback: HashMap<char, Option<fontdb::ID>>,
    /// Families looked up by name: whether the database has them (after
    /// fetching from the font cache or Google Fonts when it did not).
    families: HashMap<String, bool>,
    /// Decoded color glyph bitmaps by face, glyph and strike.
    bitmaps: crate::lru::Lru<(fontdb::ID, u16, u16), Option<Arc<GlyphBitmap>>>,
    /// Color emoji faces installed, in preference order.
    emoji: Option<Vec<fontdb::ID>>,
    /// Whether a face has color bitmaps (sbix, CBDT).
    color: HashMap<fontdb::ID, bool>,
    /// Faces resolved by (font, weight, italic, base dir) hash: matching a
    /// family by weight scans every face, so it happens once (and again
    /// when faces are added).
    resolved: HashMap<u64, fontdb::ID>,
    /// Pinned faces by (lowercase family, weight, italic): ahead of every
    /// other source until [`Fonts::unpin`].
    pins: HashMap<(String, u16, bool), fontdb::ID>,
    /// How this document sets writing systems its fonts do not cover. Empty
    /// for almost every document, which then lays out exactly as it always
    /// has.
    script_fonts: Vec<ScriptFont>,
    /// The film's own words, when it uses packs (see [`Fonts::set_own`]).
    own: Option<Arc<Vec<String>>>,
    /// The fonts this document names (see [`Fonts::set_named`]).
    named: Named,
}

/// The fonts a document names, looked up before the first of them is wanted.
#[derive(Default)]
struct Named {
    /// As it writes them, and the folder it is in.
    names: Arc<Vec<String>>,
    base: PathBuf,
    looked_up: bool,
    /// The faces of the files among them, in order.
    faces: Vec<fontdb::ID>,
    /// How often others took their place.
    changes: u64,
}

impl Named {
    /// They have to be looked up again.
    fn forget(&mut self) {
        self.looked_up = false;
        self.faces.clear();
    }
}

/// How a face came to those a document finds installed.
#[derive(Clone, Copy, PartialEq)]
enum Later {
    /// From a font file that was opened by its path.
    File,
    /// With its family.
    Fetched,
}

/// Whether a font is named by its file.
fn is_file(font: &str) -> bool {
    [".ttf", ".otf", ".ttc"].iter().any(|e| font.ends_with(e))
}

/// The fonts in a CSS family list, first choice first (one that isn't a list:
/// itself).
fn in_list(font: &str) -> impl Iterator<Item = &str> {
    font.split(',')
        .map(|f| f.trim().trim_matches(|c| c == '"' || c == '\''))
        .filter(|f| !f.is_empty())
}

/// The font files among the fonts a document names (see [`Fonts::set_named`])
/// that a family among them may be found in: text that names the family hangs
/// on them too.
pub fn files_of_families(names: &[String], base: &Path) -> Vec<PathBuf> {
    let (files, families): (Vec<&str>, Vec<&str>) = names.iter().flat_map(|n| in_list(n)).partition(|n| is_file(n));
    let families: Vec<String> = families.into_iter().map(str::to_lowercase).collect();
    let named = |n: &str| {
        families
            .iter()
            .any(|f| n.strip_prefix(f).is_some_and(|r| r.is_empty() || r.starts_with(' ')))
    };
    let has_one = |path: &PathBuf| {
        let mut db = fontdb::Database::new();
        let _ = db.load_font_file(path);
        db.faces()
            .any(|f| f.families.iter().any(|(n, _)| named(&n.to_lowercase())))
    };
    files.into_iter().map(|f| base.join(f)).filter(has_one).collect()
}

/// Whether `rest`, which follows a family's name, says a weight or a style of
/// it (`Medium Italic`), not another family (`Sans`).
fn says_weight(rest: &str) -> bool {
    const WORDS: &[&str] = &[
        "thin",
        "hairline",
        "extralight",
        "ultralight",
        "light",
        "book",
        "regular",
        "normal",
        "medium",
        "semibold",
        "demibold",
        "bold",
        "extrabold",
        "ultrabold",
        "black",
        "heavy",
        "extra",
        "ultra",
        "semi",
        "demi",
        "italic",
        "oblique",
    ];
    rest.split_whitespace().all(|w| WORDS.contains(&w))
}

/// Whether `path` is in `base` (the folder a program is in, if that is empty:
/// every path starts with an empty one).
fn is_under(path: &Path, base: &Path) -> bool {
    let up = path.components().any(|c| c == std::path::Component::ParentDir);
    let inside = match base.as_os_str().is_empty() {
        true => path.is_relative() && !path.has_root(),
        false => path.starts_with(base),
    };
    inside && !up
}

/// How a document sets one writing system: the face that stands in for each
/// requested font, and what that system's text may do. `meta.script_fonts`
/// in a document, for this render only.
#[derive(Debug, Clone, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct ScriptFont {
    /// ISO 15924 codes this row sets ("Deva", or "Hani", "Hira", "Kana" for
    /// Japanese).
    pub scripts: Vec<String>,
    /// Requested family (lowercase) to the family that sets this script,
    /// "Family@800" to set it at that weight whatever the text asks for.
    #[serde(default)]
    pub faces: HashMap<String, String>,
    /// The family for any other requested font.
    pub default: String,
    /// Size relative to the requested one, so a line reads at one size.
    #[serde(default = "one")]
    pub scale: f64,
    /// Line height relative to the requested one, for tall marks.
    #[serde(default = "one")]
    pub leading: f64,
    /// Whether letter spacing applies. Connected scripts and scripts whose
    /// letters hang from one line break apart with it.
    #[serde(default = "yes")]
    pub tracking: bool,
    /// Whether per-letter animation moves whole words instead of clusters
    /// (the same scripts).
    #[serde(default)]
    pub whole_words: bool,
    /// Language for the font's localized forms ("mr", "ur").
    #[serde(default)]
    pub language: Option<String>,
}

fn one() -> f64 {
    1.0
}

fn yes() -> bool {
    true
}

/// A font file that answers for a family, weight and style (see
/// [`Fonts::pin`]).
#[derive(Debug, Clone, PartialEq)]
pub struct FontPin {
    pub family: String,
    pub weight: u16,
    pub italic: bool,
    pub path: PathBuf,
}

/// The fonts a document says it is set with, in its `meta`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DocFonts {
    /// `meta.fonts`: files for its families (those that are on this machine,
    /// with a local `src`, as a look lab writes them).
    pub pins: Vec<FontPin>,
    /// `meta.script_fonts`: how it sets the writing systems they do not cover.
    pub scripts: Vec<ScriptFont>,
}

impl DocFonts {
    /// Those of a document's own text (none where it can't be read).
    pub fn of(json: &str) -> Result<DocFonts, String> {
        #[derive(serde::Deserialize)]
        struct File {
            #[serde(default)]
            meta: serde_json::Value,
        }
        let Ok(File { meta }) = serde_json::from_str(json) else {
            return Ok(DocFonts::default());
        };
        let text = |v: &serde_json::Value, key: &str| Some(v.get(key)?.as_str()?.to_string());
        let pin = |f: &serde_json::Value| {
            let path = PathBuf::from(text(f, "src")?);
            (path.is_absolute() && path.is_file()).then(|| FontPin {
                family: text(f, "family").unwrap_or_default(),
                weight: f.get("weight").and_then(|v| v.as_u64()).unwrap_or(400) as u16,
                italic: matches!(text(f, "style").as_deref(), Some("italic") | Some("oblique")),
                path,
            })
        };
        let pins = meta.get("fonts").and_then(|v| v.as_array());
        let scripts = meta.get("script_fonts").cloned();
        Ok(DocFonts {
            pins: pins.into_iter().flatten().filter_map(pin).collect(),
            scripts: match scripts {
                Some(rows) => serde_json::from_value(rows).map_err(|e| format!("meta.script_fonts: {e}"))?,
                None => Vec::new(),
            },
        })
    }

    pub fn is_empty(&self) -> bool {
        self.pins.is_empty() && self.scripts.is_empty()
    }
}

/// A glyph of a laid-out line: its face (the requested one, or a fallback
/// for characters it lacks), position and advance in pixels.
#[derive(Debug, Clone)]
pub struct LineGlyph {
    pub font: fontdb::ID,
    pub id: u16,
    pub x: f64,
    pub y: f64,
    pub advance: f64,
    /// Byte offset of the text it sets.
    pub cluster: usize,
    /// Pixels per font unit of its face.
    pub scale: f64,
    /// Letter spacing units before it. Each glyph's own in Latin text;
    /// a vowel sign shares its letter's, and a connected script has none.
    pub track: u32,
    /// Which animation unit it moves with, in reading order: each glyph in
    /// Latin text, a letter with its marks, or a whole word.
    pub unit: u32,
    /// Set in a stand-in face for its script: never slanted to fake italics.
    pub upright: bool,
}

/// Faces tried first for characters the requested font lacks.
const FALLBACK_FAMILIES: &[&str] = &[
    "Helvetica Neue",
    "Apple Symbols",
    "Arial Unicode MS",
    "PingFang SC",
    "Hiragino Sans",
    "Apple SD Gothic Neo",
    "Noto Sans",
    "Noto Sans Symbols 2",
    "DejaVu Sans",
    "Segoe UI Symbol",
];

/// Color emoji faces, in preference order.
const EMOJI_FAMILIES: &[&str] = &[
    "Apple Color Emoji",
    "Noto Color Emoji",
    "Segoe UI Emoji",
    "Twemoji Mozilla",
];

/// Whether `c` (followed by `next`) is shown as an emoji: characters whose
/// default presentation is emoji (Unicode's Emoji_Presentation), and any
/// character asking for it with VARIATION SELECTOR-16.
fn emoji_presentation(c: char, next: Option<char>) -> bool {
    match next {
        Some('\u{fe0f}') => return true,
        Some('\u{fe0e}') => return false,
        _ => {}
    }
    matches!(c as u32,
        0x231A..=0x231B | 0x23E9..=0x23EC | 0x23F0 | 0x23F3 | 0x25FD..=0x25FE | 0x2614..=0x2615
        | 0x2648..=0x2653 | 0x267F | 0x2693 | 0x26A1 | 0x26AA..=0x26AB | 0x26BD..=0x26BE
        | 0x26C4..=0x26C5 | 0x26CE | 0x26D4 | 0x26EA | 0x26F2..=0x26F3 | 0x26F5 | 0x26FA | 0x26FD
        | 0x2705 | 0x270A..=0x270B | 0x2728 | 0x274C | 0x274E | 0x2753..=0x2755 | 0x2757
        | 0x2795..=0x2797 | 0x27B0 | 0x27BF | 0x2B1B..=0x2B1C | 0x2B50 | 0x2B55
        | 0x1F004 | 0x1F0CF | 0x1F18E | 0x1F191..=0x1F19A | 0x1F1E6..=0x1F1FF | 0x1F201 | 0x1F21A
        | 0x1F22F | 0x1F232..=0x1F236 | 0x1F238..=0x1F23A | 0x1F250..=0x1F251 | 0x1F300..=0x1F320
        | 0x1F32D..=0x1F335 | 0x1F337..=0x1F37C | 0x1F37E..=0x1F393 | 0x1F3A0..=0x1F3CA
        | 0x1F3CF..=0x1F3D3 | 0x1F3E0..=0x1F3F0 | 0x1F3F4 | 0x1F3F8..=0x1F43E | 0x1F440
        | 0x1F442..=0x1F4FC | 0x1F4FF..=0x1F53D | 0x1F54B..=0x1F54E | 0x1F550..=0x1F567 | 0x1F57A
        | 0x1F595..=0x1F596 | 0x1F5A4 | 0x1F5FB..=0x1F64F | 0x1F680..=0x1F6C5 | 0x1F6CC
        | 0x1F6D0..=0x1F6D2 | 0x1F6D5..=0x1F6D7 | 0x1F6DC..=0x1F6DF | 0x1F6EB..=0x1F6EC
        | 0x1F6F4..=0x1F6FC | 0x1F7E0..=0x1F7EB | 0x1F7F0 | 0x1F90C..=0x1F93A | 0x1F93C..=0x1F945
        | 0x1F947..=0x1F9FF | 0x1FA70..=0x1FAFF)
}

/// Characters that belong to the one before them in an emoji sequence.
fn attaches(c: char) -> bool {
    matches!(c as u32, 0x200D | 0xFE0E | 0xFE0F | 0x20E3 | 0x1F3FB..=0x1F3FF | 0xE0020..=0xE007F)
}

/// Decodes a glyph's raster image to linear premultiplied RGBA (half
/// floats) and its placement in font units (left, bottom, width, height).
fn decode_glyph_image(
    img: &rustybuzz::ttf_parser::RasterGlyphImage,
    units_per_em: f64,
) -> Option<(u32, u32, Vec<u16>, [f64; 4])> {
    use rustybuzz::ttf_parser::RasterImageFormat;
    // Straight-alpha sRGB8 or premultiplied sRGB8 pixels.
    let (w, h, px, premultiplied): (u32, u32, Vec<u8>, bool) = match img.format {
        RasterImageFormat::PNG => {
            let im = image::load_from_memory_with_format(img.data, image::ImageFormat::Png).ok()?;
            let im = im.to_rgba8();
            (im.width(), im.height(), im.into_raw(), false)
        }
        RasterImageFormat::BitmapPremulBgra32 => {
            let (w, h) = (img.width as u32, img.height as u32);
            let mut px = img.data.get(..(w * h * 4) as usize)?.to_vec();
            for p in px.chunks_exact_mut(4) {
                p.swap(0, 2);
            }
            (w, h, px, true)
        }
        _ => return None,
    };
    if w == 0 || h == 0 {
        return None;
    }
    let lut: Vec<f32> = (0..256)
        .map(|v| {
            let c = v as f32 / 255.0;
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        })
        .collect();
    let mut rgba = Vec::with_capacity(px.len());
    for p in px.chunks_exact(4) {
        let a = p[3] as f32 / 255.0;
        let un = |v: u8| {
            if premultiplied && a > 0.0 {
                lut[((v as f32 / a).round().min(255.0)) as usize]
            } else {
                lut[v as usize]
            }
        };
        for c in [un(p[0]) * a, un(p[1]) * a, un(p[2]) * a, a] {
            rgba.push(crate::f32_to_f16(c));
        }
    }
    let s = units_per_em / img.pixels_per_em.max(1) as f64;
    // The image may be larger than its metrics say: scale to what it is.
    let (mw, mh) = (img.width.max(1) as f64, img.height.max(1) as f64);
    let place = [img.x as f64 * s, img.y as f64 * s, mw * s, mh * s];
    let _ = (w, h);
    Some((w, h, rgba, place))
}

/// A variable font instance: axis tag and value pairs.
pub type Variations = Vec<rustybuzz::Variation>;

fn variations_key(vars: &[rustybuzz::Variation]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for v in vars {
        v.tag.to_bytes().hash(&mut h);
        v.value.to_bits().hash(&mut h);
    }
    h.finish()
}

#[derive(Debug, Clone)]
pub struct ShapedGlyph {
    pub id: u16,
    /// Pen position and offset in font units.
    pub x: f32,
    pub y: f32,
    /// Advance in font units, and the byte offset of the text it came from.
    pub advance: f32,
    pub cluster: u32,
}

#[derive(Debug)]
pub struct ShapedLine {
    pub glyphs: Vec<ShapedGlyph>,
    /// Total advance in font units.
    pub advance: f32,
}

/// Applies a face's pair-kerning `kerx` subtables (formats 0, 2 and 6),
/// which rustybuzz 0.20 reads but never applies (its skipping iterator
/// ignores base glyphs), as HarfBuzz does: half of each pair's value on
/// each glyph. Faces such as macOS's Helvetica Neue kern only through
/// `kerx`. Shaping that applied a state-machine `kerx` (formats 1, 4) or
/// GPOS is left alone.
fn kerx_pairs(face: &rustybuzz::Face, infos: &[rustybuzz::GlyphInfo], pos: &mut [(i32, i32, i32)]) {
    use rustybuzz::ttf_parser::{GlyphId, kerx::Format};
    let t = face.tables();
    let Some(kerx) = t.kerx else { return };
    if t.gpos.is_some() && t.gsub.is_some() {
        return;
    }
    for sub in kerx.subtables {
        if sub.variable || !sub.horizontal || sub.has_cross_stream {
            continue;
        }
        if !matches!(sub.format, Format::Format0(_) | Format::Format2(_) | Format::Format6(_)) {
            continue;
        }
        for i in 0..infos.len().saturating_sub(1) {
            let k = sub
                .glyphs_kerning(GlyphId(infos[i].glyph_id as u16), GlyphId(infos[i + 1].glyph_id as u16))
                .unwrap_or(0) as i32;
            if k != 0 {
                let k1 = k >> 1;
                let k2 = k - k1;
                pos[i].0 += k1;
                pos[i + 1].0 += k2;
                pos[i + 1].1 += k2;
            }
        }
    }
}

struct FontMetrics {
    units_per_em: f32,
    ascender: f32,
    descender: f32,
}

/// Faces bundled into ultrafast (SIL Open Font License; see
/// examples/assets/fonts/licenses, linked from this crate's fonts/), loadable by family name or as
/// `ultrafast:sans`, `ultrafast:mono`, `ultrafast:serif`, `ultrafast:display`, `ultrafast:wide`.
const BUNDLED: &[&[u8]] = &[
    include_bytes!("../fonts/Geist-VF.ttf"),
    include_bytes!("../fonts/GeistMono-VF.ttf"),
    include_bytes!("../fonts/InstrumentSerif-Regular.ttf"),
    include_bytes!("../fonts/InstrumentSerif-Italic.ttf"),
    include_bytes!("../fonts/Fraunces-VF.ttf"),
    include_bytes!("../fonts/Fraunces-Italic-VF.ttf"),
    include_bytes!("../fonts/Unbounded-VF.ttf"),
];

/// The font files bundled into ultrafast (for tools that search faces).
pub fn bundled_fonts() -> &'static [&'static [u8]] {
    BUNDLED
}

/// The faces text is set from: the system's fonts, ultrafast's bundled
/// faces, and CSS's generic families mapped to faces this machine has.
/// The text op and SVG import both start from it.
pub fn base_database() -> fontdb::Database {
    let mut db = fontdb::Database::new();
    db.load_system_fonts();
    // Bundled faces (SIL Open Font License): the same type on every
    // machine, servers included, by family name.
    for data in BUNDLED {
        db.load_font_data(data.to_vec());
    }
    // CSS generic families resolve to faces this machine has
    // (fontdb's defaults, Arial and friends, are missing on servers):
    // on Linux what Chrome's fontconfig picks (Liberation, metric
    // twins of Arial, Times New Roman and Courier New), on a Mac what
    // Safari and Chrome show.
    let pick = |db: &fontdb::Database, names: &[&str]| {
        names
            .iter()
            .find(|n| db.faces().any(|f| f.families.iter().any(|(fam, _)| fam == *n)))
            .map(|n| n.to_string())
    };
    let mac = cfg!(target_os = "macos");
    let sans: &[&str] = if mac {
        &["Helvetica", "Arial", "Geist"]
    } else {
        &["Liberation Sans", "Arial", "DejaVu Sans", "Noto Sans", "Geist"]
    };
    let serif: &[&str] = if mac {
        &["Times", "Times New Roman", "Instrument Serif"]
    } else {
        &[
            "Liberation Serif",
            "Times New Roman",
            "DejaVu Serif",
            "Noto Serif",
            "Instrument Serif",
        ]
    };
    let mono: &[&str] = if mac {
        &["Courier", "Courier New", "Menlo", "Geist Mono"]
    } else {
        &[
            "Liberation Mono",
            "Courier New",
            "DejaVu Sans Mono",
            "Noto Sans Mono",
            "Geist Mono",
        ]
    };
    if let Some(f) = pick(&db, sans) {
        db.set_sans_serif_family(f.clone());
        db.set_cursive_family(f.clone());
        db.set_fantasy_family(f);
    }
    if let Some(f) = pick(&db, serif) {
        db.set_serif_family(f);
    }
    if let Some(f) = pick(&db, mono) {
        db.set_monospace_family(f);
    }
    db
}

impl Fonts {
    pub fn new() -> Self {
        Self {
            db: None,
            data: HashMap::new(),
            files: HashMap::new(),
            later: HashMap::new(),
            // Bounded: text edited live would otherwise grow these forever.
            shaped: crate::lru::Lru::new(4096),
            glyphs: crate::lru::Lru::new(32768),
            covers: HashMap::new(),
            fallback: HashMap::new(),
            families: HashMap::new(),
            bitmaps: crate::lru::Lru::new(512),
            emoji: None,
            color: HashMap::new(),
            resolved: HashMap::new(),
            pins: HashMap::new(),
            script_fonts: Vec::new(),
            own: None,
            named: Named::default(),
        }
    }

    /// How this document sets the writing systems its fonts do not cover,
    /// until [`Fonts::unpin`] or the next call.
    pub fn set_script_fonts(&mut self, rows: Vec<ScriptFont>) {
        self.script_fonts = rows;
    }

    /// The row that sets `c`, when a document has one for its script.
    fn script_row(&self, c: char) -> Option<usize> {
        if self.script_fonts.is_empty() {
            return None;
        }
        let script = c.script();
        if matches!(script, Script::Common | Script::Inherited | Script::Unknown) {
            return None;
        }
        let name = script.short_name();
        self.script_fonts
            .iter()
            .position(|row| row.scripts.iter().any(|s| s == name))
    }

    /// Line height multiplier of `text`: the tallest of its scripts.
    pub fn script_leading(&self, text: &str) -> f64 {
        if self.script_fonts.is_empty() {
            return 1.0;
        }
        text.chars()
            .filter_map(|c| self.script_row(c))
            .map(|row| self.script_fonts[row].leading)
            .fold(1.0, f64::max)
    }

    /// Whether `text` reads right to left (for a document that sets a
    /// script: every other document lays out as it always has).
    pub fn reads_rtl(&self, text: &str) -> bool {
        !self.script_fonts.is_empty() && unicode_bidi::get_base_direction(text) == unicode_bidi::Direction::Rtl
    }

    /// The family, weight and italic a face answers for.
    fn face_key(&mut self, id: fontdb::ID) -> (String, u16, bool) {
        if let Some(((family, weight, italic), _)) = self.pins.iter().find(|(_, v)| **v == id) {
            return (family.clone(), *weight, *italic);
        }
        self.db()
            .face(id)
            .map(|f| {
                (
                    f.families.first().map(|(n, _)| n.to_lowercase()).unwrap_or_default(),
                    f.weight.0,
                    f.style != fontdb::Style::Normal,
                )
            })
            .unwrap_or_default()
    }

    /// The face a row sets `primary`'s text in, closest to its weight.
    fn script_face(&mut self, primary: fontdb::ID, row: usize) -> Result<fontdb::ID, String> {
        let (family, weight, _) = self.face_key(primary);
        let spec = &self.script_fonts[row];
        let target = spec.faces.get(&family).unwrap_or(&spec.default).clone();
        // "Family@800": a one-weight display font asks for 400 but reads heavy.
        let (target, weight) = match target
            .rsplit_once('@')
            .and_then(|(f, w)| Some((f, w.parse::<u16>().ok()?)))
        {
            Some((f, w)) => (f.to_string(), w),
            None => (target, weight),
        };
        if let Some(id) = self.pinned(&target, weight, false) {
            return Ok(id);
        }
        let q = fontdb::Query {
            families: &[fontdb::Family::Name(&target)],
            weight: fontdb::Weight(weight),
            ..Default::default()
        };
        self.db()
            .query(&q)
            .ok_or_else(|| format!("no face for script font `{target}` (it must be pinned in meta.fonts)"))
    }

    /// The face a family and weight resolve to (for [`Fonts::missing_glyphs`]).
    pub fn lookup(&mut self, family: &str, weight: u16) -> Result<fontdb::ID, String> {
        self.resolve(family, weight, false, Path::new("."))
    }

    /// Characters of `text` no face in this document can draw, as a render
    /// would find them (a look's check, before anything renders).
    pub fn missing_glyphs(&mut self, primary: fontdb::ID, text: &str) -> Vec<char> {
        let mut out = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        for (i, &c) in chars.iter().enumerate() {
            // Spaces and the marks that draw nothing (joiners, direction marks).
            if c.is_whitespace()
                || c.is_control()
                || attaches(c)
                || matches!(c as u32, 0xAD | 0x200B..=0x200F | 0x202A..=0x202E | 0x2060..=0x2064 | 0xFEFF)
            {
                continue;
            }
            if emoji_presentation(c, chars.get(i + 1).copied()) {
                continue;
            }
            let found = match self.script_row(c) {
                Some(row) => {
                    self.has_glyph(primary, c)
                        || self.script_face(primary, row).is_ok_and(|face| self.has_glyph(face, c))
                }
                None => self.has_glyph(primary, c) || self.fallback_for(c).is_some(),
            };
            if !found && !out.contains(&c) {
                out.push(c);
            }
        }
        out
    }

    /// Pins font files to their family, weight and style: until
    /// [`Fonts::unpin`], those files answer for them ahead of every other
    /// font (installed, bundled or fetched), so text is set with exactly the
    /// files it was measured with elsewhere. Replaces earlier pins.
    pub fn pin(&mut self, pins: &[FontPin]) -> Result<(), String> {
        self.unpin();
        for p in pins {
            let ids = self.db().load_font_source(fontdb::Source::File(p.path.clone()));
            let id = *ids
                .first()
                .ok_or_else(|| format!("no font in {} (pinned for {})", p.path.display(), p.family))?;
            self.pins
                .insert((p.family.trim().to_lowercase(), p.weight, p.italic), id);
        }
        self.named.forget();
        self.forget_resolved();
        Ok(())
    }

    /// Sets text with what a document names, until [`Fonts::unpin`] (see
    /// [`Fonts::pin`] and [`Fonts::set_script_fonts`]).
    pub fn set_for(&mut self, doc: &DocFonts) -> Result<(), String> {
        self.pin(&doc.pins)?;
        self.set_script_fonts(doc.scripts.clone());
        Ok(())
    }

    /// Drops the pins (their faces leave the database).
    pub fn unpin(&mut self) {
        self.script_fonts.clear();
        if self.pins.is_empty() {
            return;
        }
        let pinned: Vec<(String, fontdb::ID)> = self.pins.drain().map(|((f, _, _), id)| (f, id)).collect();
        for (family, id) in pinned {
            self.db().remove_face(id);
            self.data.remove(&id);
            self.color.remove(&id);
            self.families.remove(&family);
        }
        self.named.forget();
        self.forget_resolved();
    }

    /// After faces come or go: lookups that may name them start over.
    fn forget_resolved(&mut self) {
        self.resolved.clear();
        self.fallback.clear();
        self.covers.clear();
        self.emoji = None;
    }

    /// The pinned face for a family closest to `weight` (same style first).
    fn pinned(&self, family: &str, weight: u16, italic: bool) -> Option<fontdb::ID> {
        if self.pins.is_empty() {
            return None;
        }
        let key = family.trim().to_lowercase();
        self.pins
            .iter()
            .filter(|((f, _, _), _)| *f == key)
            .min_by_key(|((_, w, i), _)| ((*i != italic) as u32, (*w as i32 - weight as i32).unsigned_abs()))
            .map(|(_, id)| *id)
    }

    /// Whether `family` is available, loading it from the font cache or
    /// downloading it from Google Fonts the first time it is missing (or only
    /// files opened by their path have it: those are not all there is of it).
    fn ensure_family(&mut self, family: &str) -> bool {
        let key = family.to_lowercase();
        if let Some(&ok) = self.families.get(&key) {
            return ok;
        }
        let mut ok = self.has_family(&key);
        if !ok && !self.may_read(family.trim()) {
            return false;
        }
        if !ok {
            for p in crate::fontfetch::fetch(family) {
                let faces = self.db().load_font_source(fontdb::Source::File(p));
                self.later.extend(faces.iter().map(|id| (*id, Later::Fetched)));
            }
            self.resolved.clear();
            ok = self.has_family(&key);
        }
        self.families.insert(key, ok);
        ok
    }

    /// The faces of the family `key` (lowercase), and how each came.
    fn faces_of(&mut self, key: &str) -> Vec<(fontdb::ID, Option<Later>)> {
        let of_it = |f: &&fontdb::FaceInfo| f.families.iter().any(|(n, _)| n.to_lowercase() == key);
        let ids: Vec<fontdb::ID> = self.db().faces().filter(of_it).map(|f| f.id).collect();
        ids.into_iter().map(|id| (id, self.later.get(&id).copied())).collect()
    }

    /// Whether the family `key` (lowercase) is installed, came with ultrafast
    /// or was fetched.
    fn has_family(&mut self, key: &str) -> bool {
        self.faces_of(key).iter().any(|(_, l)| *l != Some(Later::File))
    }

    /// The fonts a document names from here on (see
    /// [`ultrafast_graph::Document::fonts_named`]), and the folder it is in.
    /// They are all looked up before any text is set, files first, so what a
    /// name or a letter finds is the same whichever text is laid out first:
    /// a family that nobody has installed is set from the files that the
    /// document itself brings for it, where they have the weight.
    pub fn set_named(&mut self, names: &Arc<Vec<String>>, base: &Path) {
        let n = &self.named;
        if (Arc::ptr_eq(&n.names, names) || n.names == *names) && n.base == base {
            return;
        }
        self.named = Named {
            names: names.clone(),
            base: base.to_path_buf(),
            changes: n.changes + 1,
            ..Default::default()
        };
        // (Another document's files are not this one's.)
        for id in std::mem::take(&mut self.files).into_values().flatten() {
            self.db().remove_face(id);
            self.data.remove(&id);
            self.color.remove(&id);
            self.later.remove(&id);
        }
        self.families.clear();
        self.forget_resolved();
    }

    /// The fonts [`Fonts::set_named`] was told of last.
    pub fn named(&self) -> &Arc<Vec<String>> {
        &self.named.names
    }

    /// Changes whenever [`Fonts::set_named`] is told of other fonts than
    /// before: text laid out until then may be set in others now.
    pub fn changes(&self) -> u64 {
        self.named.changes
    }

    /// Looks up the fonts the document names, unless that was done before.
    /// (What can't be found is told of where it is wanted.)
    fn look_up_named(&mut self) {
        if std::mem::replace(&mut self.named.looked_up, true) {
            return;
        }
        let (names, base) = (self.named.names.clone(), self.named.base.clone());
        for file in names.iter().flat_map(|n| in_list(n)).filter(|n| is_file(n)) {
            if let Ok(faces) = self.open(file, &base) {
                self.named.faces.extend(faces);
            }
        }
        // (Several at once, where they have to be downloaded first.)
        let first = names.iter().filter_map(|n| in_list(n).next());
        let first: Vec<String> = first.map(str::to_string).collect();
        let missing: Vec<String> = first.into_iter().filter(|n| self.lacks(n)).collect();
        if missing.len() > 1 {
            crate::fontfetch::prefetch(&missing);
        }
        for n in names.iter() {
            let _ = in_list(n).any(|n| !self.lacks(n) || self.ensure_family(n));
        }
        self.forget_resolved();
    }

    /// The face of `font` in the files the document names, unless that family
    /// is installed: one of this weight, or one that has every weight.
    fn in_own_files(&mut self, font: &str, weight: u16, italic: bool) -> Option<fontdb::ID> {
        if self.named.faces.is_empty() {
            return None;
        }
        let faces = self.faces_of(&font.to_lowercase());
        if faces.iter().any(|(_, l)| l.is_none()) {
            return None;
        }
        let mut own = self.named.faces.clone();
        own.retain(|id| faces.iter().any(|f| f.0 == *id));
        // (A condensed one is not what the family's name asks for.)
        let of_style =
            |f: &fontdb::FaceInfo| f.stretch == fontdb::Stretch::Normal && (f.style != fontdb::Style::Normal) == italic;
        own.retain(|id| self.db().face(*id).is_some_and(of_style));
        let has = |db: &fontdb::Database, id| db.face(id).is_some_and(|f| f.weight.0 == weight);
        let varies = |a: Vec<([u8; 4], f32, f32, f32)>| a.iter().any(|a| &a.0 == b"wght");
        let exact = own.iter().copied().find(|id| has(self.db(), *id));
        exact.or_else(|| own.into_iter().find(|id| self.axes(*id).is_ok_and(varies)))
    }

    /// Whether `family` is a named family this machine does not have yet
    /// (generic families, ultrafast's aliases and font files never are).
    pub fn lacks(&mut self, family: &str) -> bool {
        let key = family.trim().to_lowercase();
        let generic = matches!(
            key.as_str(),
            "" | "sans-serif"
                | "serif"
                | "monospace"
                | "cursive"
                | "fantasy"
                | "system-ui"
                | "ui-sans-serif"
                | "ui-serif"
                | "ui-monospace"
                | "-apple-system"
                | "blinkmacsystemfont"
        );
        if generic || key.starts_with("ultrafast:") || [".ttf", ".otf", ".ttc"].iter().any(|e| key.ends_with(e)) {
            return false;
        }
        // (Nothing is fetched for a pack.)
        if !self.may_read(family.trim()) {
            return false;
        }
        if self.pins.keys().any(|(f, _, _)| *f == key) {
            return false;
        }
        if let Some(&ok) = self.families.get(&key) {
            return !ok;
        }
        !self
            .db()
            .faces()
            .any(|f| f.families.iter().any(|(n, _)| n.to_lowercase() == key))
    }

    fn db(&mut self) -> &mut fontdb::Database {
        self.db.get_or_insert_with(base_database)
    }

    /// Resolves a font from a family name, a CSS family list (`"Poppins",
    /// sans-serif`: the first one this machine has or can fetch), a CSS
    /// generic family, or a font file path.
    fn resolve(&mut self, font: &str, weight: u16, italic: bool, base: &Path) -> Result<fontdb::ID, String> {
        let key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (font, weight, italic, base).hash(&mut h);
            h.finish()
        };
        self.look_up_named();
        if let Some(&id) = self.resolved.get(&key) {
            return Ok(id);
        }
        let id = self.resolve_uncached(font, weight, italic, base)?;
        self.resolved.insert(key, id);
        Ok(id)
    }

    fn resolve_uncached(&mut self, font: &str, weight: u16, italic: bool, base: &Path) -> Result<fontdb::ID, String> {
        let names: Vec<&str> = in_list(font).collect();
        if names.len() > 1 {
            for (i, name) in names.iter().enumerate() {
                if let Some(id) = self.resolve_one(name, weight, italic, base, i + 1 == names.len())? {
                    return Ok(id);
                }
            }
        }
        self.resolve_one(names.first().copied().unwrap_or(""), weight, italic, base, true)?
            .ok_or_else(|| format!("no font matches `{font}`"))
    }

    /// The faces in a font file.
    fn open(&mut self, font: &str, base: &Path) -> Result<Vec<fontdb::ID>, String> {
        let path = if Path::new(font).is_absolute() {
            PathBuf::from(font)
        } else {
            base.join(font)
        };
        // A service rendering many callers' documents reads font files
        // only from the document's own inputs (its base directory), so
        // markup cannot name another path on the machine.
        if std::env::var("ULTRAFAST_NO_EXTERNAL_FILES").as_deref() == Ok("1") && !is_under(&path, base) {
            return Err(format!("font file {} is outside the document's inputs", path.display()));
        }
        if !self.may_read(font) {
            return Err("a pack names a font file: packs use the fonts that come with ultrafast".into());
        }
        if let Some(faces) = self.files.get(&path) {
            return Ok(faces.clone());
        }
        let faces = self.db().load_font_source(fontdb::Source::File(path.clone())).to_vec();
        self.resolved.clear();
        if faces.is_empty() {
            return Err(format!("no font in {}", path.display()));
        }
        self.later.extend(faces.iter().map(|id| (*id, Later::File)));
        self.files.insert(path, faces.clone());
        Ok(faces)
    }

    /// One family (or a file); with `fallback`, a missing family resolves
    /// to the sans-serif family instead of None.
    fn resolve_one(
        &mut self,
        font: &str,
        weight: u16,
        italic: bool,
        base: &Path,
        fallback: bool,
    ) -> Result<Option<fontdb::ID>, String> {
        if is_file(font) {
            return self.open(font, base).map(|faces| faces.first().copied());
        }
        if let Some(id) = self.pinned(font, weight, italic) {
            return Ok(Some(id));
        }
        let font = match font {
            "ultrafast:sans" => "Geist",
            "ultrafast:mono" => "Geist Mono",
            "ultrafast:serif" => "Instrument Serif",
            "ultrafast:display" => "Fraunces",
            "ultrafast:wide" => "Unbounded",
            f => f,
        };
        let generic = match font.to_ascii_lowercase().as_str() {
            "sans-serif" | "system-ui" | "ui-sans-serif" | "-apple-system" | "blinkmacsystemfont" => {
                Some(fontdb::Family::SansSerif)
            }
            "serif" | "ui-serif" => Some(fontdb::Family::Serif),
            "monospace" | "ui-monospace" => Some(fontdb::Family::Monospace),
            "cursive" => Some(fontdb::Family::Cursive),
            "fantasy" => Some(fontdb::Family::Fantasy),
            _ => None,
        };
        if !font.is_empty() && generic.is_none() {
            if let Some(id) = self.in_own_files(font, weight, italic) {
                return Ok(Some(id));
            }
            self.ensure_family(font);
        }
        let families: Vec<fontdb::Family> = if let Some(g) = generic {
            vec![g, fontdb::Family::SansSerif]
        } else if font.is_empty() {
            vec![
                fontdb::Family::Name("Helvetica Neue"),
                fontdb::Family::Name("Geist"),
                fontdb::Family::SansSerif,
            ]
        } else if fallback {
            vec![fontdb::Family::Name(font), fontdb::Family::SansSerif]
        } else {
            vec![fontdb::Family::Name(font)]
        };
        let q = fontdb::Query {
            families: &families,
            weight: fontdb::Weight(weight),
            stretch: fontdb::Stretch::Normal,
            style: if italic {
                fontdb::Style::Italic
            } else {
                fontdb::Style::Normal
            },
        };
        let Some(found) = self.db().query(&q) else {
            return Ok(None);
        };
        if font.is_empty() || generic.is_some() {
            return Ok(Some(found));
        }
        // Google's static families name each extra weight as its own family
        // ("Poppins Medium", weight class 500), which a query for "Poppins"
        // never sees, so 500 fell back to 400. Match those faces by weight.
        let key = font.to_lowercase();
        let prefix = format!("{key} ");
        let want_italic = italic;
        // A face of another width is not a weight of this family, even when
        // its file calls it a member with normal width ("Helvetica Neue
        // Condensed Black" in macOS's HelveticaNeue.ttc).
        let other_width = |f: &fontdb::FaceInfo| {
            let names = format!(
                "{} {}",
                f.post_script_name,
                f.families.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>().join(" ")
            )
            .to_lowercase();
            f.stretch != fontdb::Stretch::Normal
                || ["condensed", "compressed", "narrow", "extended", "expanded"]
                    .iter()
                    .any(|w| names.contains(w) && !key.contains(w))
        };
        // (Nor is another family the document is set in a weight of this one:
        // Merriweather Sans, next to Merriweather.)
        let mut others: Vec<String> = self
            .named
            .names
            .iter()
            .flat_map(|n| in_list(n))
            .map(str::to_lowercase)
            .collect();
        for id in self.named.faces.clone() {
            let families = self.db().face(id).into_iter().flat_map(|f| &f.families);
            others.extend(families.map(|(n, _)| n.to_lowercase()));
        }
        let other = |n: &String| n.strip_prefix(&prefix).is_some_and(|rest| !says_weight(rest)) && others.contains(n);
        let mut best: Option<(fontdb::ID, i32, bool)> = None;
        for f in self.db().faces() {
            let named = f.families.iter().any(|(n, _)| {
                let n = n.to_lowercase();
                n == key || n.starts_with(&prefix) && !other(&n)
            });
            if !named || other_width(f) {
                continue;
            }
            let style_ok = (f.style != fontdb::Style::Normal) == want_italic;
            let d = (f.weight.0 as i32 - weight as i32).abs();
            let better = match best {
                None => true,
                Some((_, bd, bs)) => (style_ok && !bs) || (style_ok == bs && d < bd),
            };
            if better {
                best = Some((f.id, d, style_ok));
            }
        }
        let found_d = self
            .db()
            .face(found)
            .map(|f| (f.weight.0 as i32 - weight as i32).abs())
            .unwrap_or(i32::MAX);
        let found_style = self
            .db()
            .face(found)
            .is_some_and(|f| (f.style != fontdb::Style::Normal) == want_italic);
        let found_width = self.db().face(found).is_some_and(other_width);
        match best {
            Some((id, d, style_ok)) if found_width || (style_ok && (d < found_d || !found_style)) => Ok(Some(id)),
            _ => Ok(Some(found)),
        }
    }

    /// Whether a face is an italic or oblique design.
    fn is_italic(&mut self, id: fontdb::ID) -> bool {
        self.db().face(id).is_some_and(|f| f.style != fontdb::Style::Normal)
    }

    fn face_data(&mut self, id: fontdb::ID) -> Result<(Arc<Vec<u8>>, u32), String> {
        if let Some(d) = self.data.get(&id) {
            return Ok(d.clone());
        }
        let d = self
            .db()
            .with_face_data(id, |data, index| (Arc::new(data.to_vec()), index))
            .ok_or("font data unavailable")?;
        self.data.insert(id, d.clone());
        Ok(d)
    }

    fn metrics(&mut self, id: fontdb::ID) -> Result<FontMetrics, String> {
        let (data, index) = self.face_data(id)?;
        let face = rustybuzz::Face::from_slice(&data, index).ok_or("unparseable font")?;
        Ok(FontMetrics {
            units_per_em: face.units_per_em() as f32,
            ascender: face.ascender() as f32,
            descender: face.descender() as f32,
        })
    }

    /// Variation axes of a face: (tag, min, default, max).
    fn axes(&mut self, id: fontdb::ID) -> Result<Vec<([u8; 4], f32, f32, f32)>, String> {
        let (data, index) = self.face_data(id)?;
        let face = rustybuzz::Face::from_slice(&data, index).ok_or("unparseable font")?;
        Ok(face
            .variation_axes()
            .into_iter()
            .map(|a| (a.tag.to_bytes(), a.min_value, a.def_value, a.max_value))
            .collect())
    }

    fn has_glyph(&mut self, id: fontdb::ID, c: char) -> bool {
        if let Some(&v) = self.covers.get(&(id, c)) {
            return v;
        }
        let v = self
            .db()
            .with_face_data(id, |data, index| {
                rustybuzz::Face::from_slice(data, index).is_some_and(|f| f.glyph_index(c).is_some())
            })
            .unwrap_or(false);
        self.covers.insert((id, c), v);
        v
    }

    /// A face that has `c`: preferred fallback families first, then any.
    fn fallback_for(&mut self, c: char) -> Option<fontdb::ID> {
        if let Some(v) = self.fallback.get(&c) {
            return *v;
        }
        let mut found = None;
        for fam in FALLBACK_FAMILIES {
            let q = fontdb::Query {
                families: &[fontdb::Family::Name(fam)],
                ..Default::default()
            };
            if let Some(id) = self.db().query(&q)
                && self.has_glyph(id, c)
            {
                found = Some(id);
                break;
            }
        }
        if found.is_none() {
            let ids: Vec<fontdb::ID> = self.db().faces().map(|f| f.id).collect();
            found = ids.into_iter().find(|&id| self.has_glyph(id, c));
        }
        self.fallback.insert(c, found);
        found
    }

    /// The words a film that uses packs says itself (None: any other film,
    /// which names what files it likes). In it, a font file is opened and a
    /// font fetched only if the film itself names it: nothing that comes from
    /// a pack can, however it was put together.
    pub fn set_own(&mut self, own: Option<Arc<Vec<String>>>) {
        let same = match (&self.own, &own) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
            _ => false,
        };
        if !same {
            // (What another film could look up may not be this one's.)
            self.resolved.clear();
            self.named.forget();
        }
        self.own = own;
    }

    /// What [`Fonts::set_own`] was told last: None for a film without packs.
    pub fn own(&self) -> Option<Arc<Vec<String>>> {
        self.own.clone()
    }

    /// Whether a font file may be opened, or a font fetched, by this name.
    fn may_read(&self, name: &str) -> bool {
        let Some(own) = &self.own else { return true };
        // (The whole name, not a part of a longer one.)
        let edge = |c: Option<char>| c.is_none_or(|c| c.is_whitespace() || "\"'=,;{}()[]".contains(c));
        !name.is_empty()
            && own.iter().any(|w| {
                w.match_indices(name)
                    .any(|(i, _)| edge(w[..i].chars().next_back()) && edge(w[i + name.len()..].chars().next()))
            })
    }

    /// The preferred color emoji face that has `c`.
    fn emoji_face(&mut self, c: char) -> Option<fontdb::ID> {
        if self.emoji.is_none() {
            let mut ids = self.emoji_faces();
            // Color emoji are drawn from bitmap strikes. Windows has only
            // Segoe UI Emoji (COLR layers) and a server may have none: then
            // Noto Color Emoji, what the render service draws with, is
            // fetched once.
            if !ids.iter().any(|&id| self.has_color_bitmaps(id)) {
                // (None is fetched for a letter that only a pack has.)
                if self.own.as_ref().is_some_and(|own| !own.iter().any(|w| w.contains(c))) {
                    return ids.into_iter().find(|&id| self.has_glyph(id, c));
                }
                for p in crate::fontfetch::fetch_emoji() {
                    let _ = self.db().load_font_file(&p);
                }
                ids = self.emoji_faces();
            }
            self.emoji = Some(ids);
        }
        let ids = self.emoji.clone().unwrap_or_default();
        ids.into_iter().find(|&id| self.has_glyph(id, c))
    }

    /// Installed emoji faces, in order of preference.
    fn emoji_faces(&mut self) -> Vec<fontdb::ID> {
        let mut ids = Vec::new();
        for fam in EMOJI_FAMILIES {
            let q = fontdb::Query {
                families: &[fontdb::Family::Name(fam)],
                ..Default::default()
            };
            if let Some(id) = self.db().query(&q) {
                ids.push(id);
            }
        }
        ids
    }

    /// Whether a face draws (some) glyphs from color bitmaps.
    pub fn has_color_bitmaps(&mut self, id: fontdb::ID) -> bool {
        if let Some(&c) = self.color.get(&id) {
            return c;
        }
        let c = self.face_data(id).ok().is_some_and(|(data, index)| {
            rustybuzz::ttf_parser::Face::parse(&data, index)
                .is_ok_and(|f| f.tables().sbix.is_some() || f.tables().cbdt.is_some())
        });
        self.color.insert(id, c);
        c
    }

    /// The bitmap of a color glyph at the strike nearest `ppem` (pixels per
    /// em on screen), or None for glyphs without one.
    pub fn glyph_bitmap(&mut self, id: fontdb::ID, glyph: u16, ppem: f64) -> Option<Arc<GlyphBitmap>> {
        let (data, index) = self.face_data(id).ok()?;
        let face = rustybuzz::ttf_parser::Face::parse(&data, index).ok()?;
        let want = ppem.ceil().clamp(1.0, u16::MAX as f64) as u16;
        let img = face.glyph_raster_image(rustybuzz::ttf_parser::GlyphId(glyph), want)?;
        let key = (id, glyph, img.pixels_per_em);
        if let Some(b) = self.bitmaps.get(&key) {
            return b;
        }
        let decoded = decode_glyph_image(&img, face.units_per_em() as f64).map(|(width, height, rgba, place)| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            key.hash(&mut h);
            Arc::new(GlyphBitmap {
                key: h.finish(),
                width,
                height,
                rgba,
                place,
            })
        });
        self.bitmaps.insert(key, decoded.clone());
        decoded
    }

    /// Shapes a line in `primary`, setting characters it has no glyph for
    /// in a fallback face (split into runs; variations apply to `primary`).
    pub fn layout(
        &mut self,
        primary: fontdb::ID,
        text: &str,
        size: f64,
        features: &[rustybuzz::Feature],
        vars: &[rustybuzz::Variation],
    ) -> Result<(Vec<LineGlyph>, f64), String> {
        if !self.script_fonts.is_empty() {
            return self.layout_scripts(primary, text, size, features, vars);
        }
        // Runs of characters by the face that sets them. Characters shown
        // as emoji by default (or asking for it with VS16) are set in a
        // color emoji face, as browsers do, even when the font has a plain
        // glyph for them.
        let mut runs: Vec<(fontdb::ID, usize, usize)> = Vec::new();
        let mut chars = text.char_indices().peekable();
        while let Some((i, c)) = chars.next() {
            let next = chars.peek().map(|&(_, n)| n);
            let face = if c.is_whitespace() || c.is_control() {
                primary
            } else if let Some(e) = emoji_presentation(c, next).then(|| self.emoji_face(c)).flatten() {
                e
            } else if self.has_glyph(primary, c) {
                primary
            } else {
                self.fallback_for(c).unwrap_or(primary)
            };
            match runs.last_mut() {
                // Joiners, variation selectors, keycaps, skin tones and tag
                // characters stay with what they attach to, so the face
                // shapes the whole sequence (one glyph for a family or flag).
                Some(r) if r.0 == face || attaches(c) => r.2 = i + c.len_utf8(),
                _ => runs.push((face, i, i + c.len_utf8())),
            }
        }
        let mut out = Vec::new();
        let mut pen = 0.0f64;
        for (face, start, end) in runs {
            let fv: &[rustybuzz::Variation] = if face == primary { vars } else { &[] };
            let shaped = self.shape(face, &text[start..end], features, fv, None, None)?;
            let scale = size / self.metrics(face)?.units_per_em as f64;
            for g in &shaped.glyphs {
                let k = out.len() as u32;
                out.push(LineGlyph {
                    font: face,
                    id: g.id,
                    x: pen + g.x as f64 * scale,
                    y: g.y as f64 * scale,
                    advance: g.advance as f64 * scale,
                    cluster: start + g.cluster as usize,
                    scale,
                    track: k,
                    unit: k,
                    upright: false,
                });
            }
            pen += shaped.advance as f64 * scale;
        }
        Ok((out, pen))
    }

    /// [`Fonts::layout`] for a document that sets scripts: each character in
    /// the face its script's row gives (unless the requested font has all of
    /// that stretch itself), right-to-left text in visual order, spacing and
    /// animation by whole clusters or words.
    fn layout_scripts(
        &mut self,
        primary: fontdb::ID,
        text: &str,
        size: f64,
        features: &[rustybuzz::Feature],
        vars: &[rustybuzz::Variation],
    ) -> Result<(Vec<LineGlyph>, f64), String> {
        let mut out: Vec<LineGlyph> = Vec::new();
        let mut pen = 0.0f64;
        let (mut track, mut unit) = (0u32, 0u32);
        let info = unicode_bidi::BidiInfo::new(text, None);
        for para in &info.paragraphs {
            let (levels, level_runs) = info.visual_runs(para, para.range.clone());
            for level_run in level_runs {
                let rtl = levels[level_run.start].is_rtl();
                let mut pieces = self.script_pieces(primary, text, level_run.clone())?;
                if rtl {
                    pieces.reverse();
                }
                let dir = if rtl {
                    rustybuzz::Direction::RightToLeft
                } else {
                    rustybuzz::Direction::LeftToRight
                };
                for (face, row, start, end) in pieces {
                    let spec = row.map(|r| self.script_fonts[r].clone());
                    let fv: &[rustybuzz::Variation] = if face == primary { vars } else { &[] };
                    let language = spec.as_ref().and_then(|s| s.language.clone());
                    let shaped = self.shape(face, &text[start..end], features, fv, Some(dir), language.as_deref())?;
                    let scale = size * spec.as_ref().map_or(1.0, |s| s.scale) / self.metrics(face)?.units_per_em as f64;
                    let (spaced, whole) = spec.as_ref().map_or((true, false), |s| (s.tracking, s.whole_words));
                    if !out.is_empty() {
                        track += 1;
                        unit += 1;
                    }
                    let mut previous: Option<u32> = None;
                    for g in &shaped.glyphs {
                        // Latin glyphs each move alone; in a stand-in face a
                        // cluster (a letter and its marks) moves as one.
                        let cluster = start + g.cluster as usize;
                        let new_cluster = previous.is_some_and(|p| row.is_none() || p != g.cluster);
                        if new_cluster && (spaced || row.is_none()) {
                            track += 1;
                        }
                        if new_cluster {
                            let at_space = text[cluster..].chars().next().is_some_and(char::is_whitespace);
                            let after_space = out.last().is_some_and(|l: &LineGlyph| {
                                text[l.cluster..].chars().next().is_some_and(char::is_whitespace)
                            });
                            if !whole || at_space || after_space {
                                unit += 1;
                            }
                        }
                        previous = Some(g.cluster);
                        out.push(LineGlyph {
                            font: face,
                            id: g.id,
                            x: pen + g.x as f64 * scale,
                            y: g.y as f64 * scale,
                            advance: g.advance as f64 * scale,
                            cluster,
                            scale,
                            track,
                            unit,
                            upright: row.is_some(),
                        });
                    }
                    pen += shaped.advance as f64 * scale;
                }
            }
        }
        // Reading order: a right-to-left line reveals from its right.
        if unicode_bidi::get_base_direction(text) == unicode_bidi::Direction::Rtl {
            let last = out.iter().map(|g| g.unit).max().unwrap_or(0);
            for g in &mut out {
                g.unit = last - g.unit;
            }
        }
        Ok((out, pen))
    }

    /// Stretches of `text[range]` (in logical order) by the face that sets
    /// them: (face, script row, start, end).
    fn script_pieces(
        &mut self,
        primary: fontdb::ID,
        text: &str,
        range: std::ops::Range<usize>,
    ) -> Result<Vec<(fontdb::ID, Option<usize>, usize, usize)>, String> {
        let chars: Vec<(usize, char)> = text[range.clone()]
            .char_indices()
            .map(|(i, c)| (i + range.start, c))
            .collect();
        let mut pieces: Vec<(fontdb::ID, Option<usize>, usize, usize)> = Vec::new();
        // The face for the stretch of one script being read, and where it ends.
        let mut stretch: Option<(usize, fontdb::ID)> = None;
        for (index, &(at, c)) in chars.iter().enumerate() {
            let end = at + c.len_utf8();
            let next = chars.get(index + 1).map(|&(_, n)| n);
            let row = self.script_row(c);
            let neutral = matches!(c.script(), Script::Common | Script::Inherited | Script::Unknown);
            let (face, face_row) = if let Some(e) = emoji_presentation(c, next).then(|| self.emoji_face(c)).flatten() {
                (e, None)
            } else if let Some(r) = row {
                let face = match stretch {
                    Some((until, face)) if index < until => face,
                    _ => {
                        // The stretch runs to the next letter of another script.
                        let until = chars[index..]
                            .iter()
                            .position(|&(_, n)| {
                                self.script_row(n) != Some(r)
                                    && !matches!(n.script(), Script::Common | Script::Inherited | Script::Unknown)
                            })
                            .map_or(chars.len(), |p| index + p);
                        // A font that has every letter of it sets it itself.
                        let mut own = true;
                        for &(_, n) in &chars[index..until] {
                            if self.script_row(n) == Some(r) && !self.has_glyph(primary, n) {
                                own = false;
                                break;
                            }
                        }
                        let face = if own { primary } else { self.script_face(primary, r)? };
                        stretch = Some((until, face));
                        face
                    }
                };
                // A letter even the stand-in lacks still gets a glyph.
                if self.has_glyph(face, c) {
                    (face, (face != primary).then_some(r))
                } else {
                    (self.fallback_for(c).unwrap_or(face), Some(r))
                }
            } else if neutral {
                // Spaces, digits, punctuation and marks stay with what they
                // are next to when its face can draw them.
                match pieces.last() {
                    Some(&(face, r, _, _))
                        if c.is_whitespace()
                            || c.is_control()
                            || attaches(c)
                            || c == '\u{200C}'
                            || self.has_glyph(face, c) =>
                    {
                        (face, r)
                    }
                    _ => {
                        let ahead = chars[index + 1..]
                            .iter()
                            .find(|&&(_, n)| {
                                !matches!(n.script(), Script::Common | Script::Inherited | Script::Unknown)
                            })
                            .and_then(|&(_, n)| self.script_row(n));
                        let candidate = match ahead {
                            Some(r) => Some((self.script_face(primary, r)?, r)),
                            None => None,
                        };
                        match candidate {
                            Some((face, r)) if self.has_glyph(face, c) && !self.has_glyph(primary, c) => {
                                (face, Some(r))
                            }
                            _ if c.is_whitespace() || c.is_control() || self.has_glyph(primary, c) => (primary, None),
                            _ => (self.fallback_for(c).unwrap_or(primary), None),
                        }
                    }
                }
            } else if self.has_glyph(primary, c) {
                (primary, None)
            } else {
                (self.fallback_for(c).unwrap_or(primary), None)
            };
            match pieces.last_mut() {
                Some(last) if last.0 == face && last.1 == face_row => last.3 = end,
                _ => pieces.push((face, face_row, at, end)),
            }
        }
        Ok(pieces)
    }

    fn shape(
        &mut self,
        id: fontdb::ID,
        text: &str,
        features: &[rustybuzz::Feature],
        vars: &[rustybuzz::Variation],
        direction: Option<rustybuzz::Direction>,
        language: Option<&str>,
    ) -> Result<Arc<ShapedLine>, String> {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        id.hash(&mut h);
        text.hash(&mut h);
        if direction.is_some() || language.is_some() {
            format!("{direction:?}{language:?}").hash(&mut h);
        }
        for f in features {
            format!("{f:?}").hash(&mut h);
        }
        variations_key(vars).hash(&mut h);
        let key = h.finish();
        if let Some(s) = self.shaped.get(&key) {
            return Ok(s);
        }
        let (data, index) = self.face_data(id)?;
        let mut face = rustybuzz::Face::from_slice(&data, index).ok_or("unparseable font")?;
        if !vars.is_empty() {
            face.set_variations(vars);
        }
        let mut buf = rustybuzz::UnicodeBuffer::new();
        buf.push_str(text);
        buf.guess_segment_properties();
        if let Some(direction) = direction {
            buf.set_direction(direction);
        }
        if let Some(language) = language.and_then(|l| l.parse().ok()) {
            buf.set_language(language);
        }
        let out = rustybuzz::shape(&face, features, buf);
        let mut pos: Vec<(i32, i32, i32)> = out
            .glyph_positions()
            .iter()
            .map(|p| (p.x_advance, p.x_offset, p.y_offset))
            .collect();
        let kerning = !features
            .iter()
            .any(|f| f.tag == rustybuzz::ttf_parser::Tag::from_bytes(b"kern") && f.value == 0);
        if kerning {
            kerx_pairs(&face, out.glyph_infos(), &mut pos);
        }
        let mut pen = 0.0f32;
        let mut glyphs = Vec::with_capacity(out.len());
        for (info, &(adv, xo, yo)) in out.glyph_infos().iter().zip(&pos) {
            glyphs.push(ShapedGlyph {
                id: info.glyph_id as u16,
                x: pen + xo as f32,
                y: yo as f32,
                advance: adv as f32,
                cluster: info.cluster,
            });
            pen += adv as f32;
        }
        let line = Arc::new(ShapedLine { glyphs, advance: pen });
        self.shaped.insert(key, line.clone());
        Ok(line)
    }

    /// Glyph outline in font units, y up.
    fn glyph(&mut self, id: fontdb::ID, glyph: u16, vars: &[rustybuzz::Variation]) -> Result<Arc<BezPath>, String> {
        let vkey = variations_key(vars);
        if let Some(p) = self.glyphs.get(&(id, glyph, vkey)) {
            return Ok(p);
        }
        let (data, index) = self.face_data(id)?;
        let mut face = rustybuzz::Face::from_slice(&data, index).ok_or("unparseable font")?;
        if !vars.is_empty() {
            face.set_variations(vars);
        }
        struct B(BezPath);
        impl rustybuzz::ttf_parser::OutlineBuilder for B {
            fn move_to(&mut self, x: f32, y: f32) {
                self.0.move_to((x as f64, y as f64));
            }
            fn line_to(&mut self, x: f32, y: f32) {
                self.0.line_to((x as f64, y as f64));
            }
            fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
                self.0.quad_to((x1 as f64, y1 as f64), (x as f64, y as f64));
            }
            fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
                self.0
                    .curve_to((x1 as f64, y1 as f64), (x2 as f64, y2 as f64), (x as f64, y as f64));
            }
            fn close(&mut self) {
                self.0.close_path();
            }
        }
        let mut b = B(BezPath::new());
        face.outline_glyph(rustybuzz::ttf_parser::GlyphId(glyph), &mut b);
        let p = Arc::new(b.0);
        self.glyphs.insert((id, glyph, vkey), p.clone());
        Ok(p)
    }
}

impl Default for Fonts {
    fn default() -> Self {
        Self::new()
    }
}

struct Reader<'a> {
    id: &'a str,
    node: &'a Node,
    t: f64,
}

impl Reader<'_> {
    fn vecn(&self, name: &str, default: &[f64]) -> ultrafast_graph::Vals {
        let mut v = self
            .node
            .params
            .get(name)
            .and_then(|p| p.eval_vals(self.t))
            .unwrap_or_else(|| ultrafast_graph::Vals::from_slice(default));
        // Broadcast a scalar to the expected width; pad or truncate otherwise.
        if v.len() == 1 && default.len() > 1 {
            v = ultrafast_graph::Vals::filled(v[0], default.len());
        }
        v.resize(default.len(), 0.0);
        v
    }
    /// `name` as `N` numbers, as [`Reader::vecn`] reads it: one number stands
    /// for all of them, and what is missing is 0.
    fn arr<const N: usize>(&self, name: &str, default: [f64; N]) -> [f64; N] {
        Nums::of(self.node, name, default).at(self.t)
    }
    fn num(&self, name: &str, default: f64) -> f64 {
        self.arr(name, [default])[0]
    }
    fn text(&self, name: &str) -> Option<&str> {
        text(self.node, name)
    }
    /// Its outline is too large to draw.
    fn endless(&self) -> GeomError {
        GeomError::Endless(self.id.to_string())
    }

    /// The path that the param `name` holds as path data.
    fn svg(&self, name: &str, d: &str) -> Result<BezPath, GeomError> {
        read_path(d).map_err(|e| match e {
            PathTrouble::Endless => self.endless(),
            PathTrouble::Invalid(e) => self.bad(name, format!("invalid SVG path data: {e}")),
        })
    }

    /// `path`, if it is not too large to be drawn as it is.
    fn drawn(&self, path: BezPath) -> Result<BezPath, GeomError> {
        match fits(&path, TOLERANCE, may_come_to()) {
            Ok(()) => Ok(path),
            Err(Endless) => Err(self.endless()),
        }
    }

    fn bad(&self, param: &str, reason: impl Into<String>) -> GeomError {
        GeomError::BadParam {
            node: self.id.to_string(),
            param: param.to_string(),
            reason: reason.into(),
        }
    }
}

/// The node's own placement: position, anchor, scale, rotation (degrees).
/// Unlike the `transform` op, geometry stays vector until rasterization.
fn placement(r: &Reader, default_anchor: [f64; 2]) -> Affine {
    Placement::of(r.node, default_anchor).at(r.t)
}

/// A node's own placement, its params found once: for asking at many times.
#[derive(Debug, Clone)]
pub struct Placement<'a> {
    position: Nums<'a, 2>,
    anchor: Nums<'a, 2>,
    scale: Nums<'a, 2>,
    rotation: Nums<'a, 1>,
}

impl<'a> Placement<'a> {
    fn of(node: &'a Node, default_anchor: [f64; 2]) -> Self {
        Placement {
            position: Nums::of(node, "position", default_anchor),
            anchor: Nums::of(node, "anchor", default_anchor),
            scale: Nums::of(node, "scale", [1.0, 1.0]),
            rotation: Nums::of(node, "rotation", [0.0]),
        }
    }

    /// A path's (None: a shape's is in its outline).
    pub fn of_path(node: &'a Node) -> Option<Self> {
        (!node.params.contains_key(SHAPE)).then(|| Placement::of(node, [0.0, 0.0]))
    }

    /// With params of its own, for keeping longer than the node.
    pub fn owned(self) -> Placement<'static> {
        Placement {
            position: self.position.owned(),
            anchor: self.anchor.owned(),
            scale: self.scale.owned(),
            rotation: self.rotation.owned(),
        }
    }

    /// Whether it changes over time.
    pub fn changes(&self) -> bool {
        let vectors = [&self.position, &self.anchor, &self.scale];
        vectors.iter().any(|v| v.changes()) || self.rotation.changes()
    }

    /// At the node's own time `t`.
    pub fn at(&self, t: f64) -> Affine {
        let (pos, anchor, scale) = (self.position.at(t), self.anchor.at(t), self.scale.at(t));
        let rot = self.rotation.at(t)[0].to_radians();
        Affine::translate(pos[0], pos[1])
            .mul(Affine::rotate(rot))
            .mul(Affine::scale(scale[0], scale[1]))
            .mul(Affine::translate(-anchor[0], -anchor[1]))
    }
}

/// [`placement`] with no `position`: how a node is turned and sized about its
/// anchor.
fn turn(r: &Reader, default_anchor: [f64; 2]) -> Affine {
    let anchor = r.vecn("anchor", &default_anchor);
    let scale = r.vecn("scale", &[1.0, 1.0]);
    let rot = r.num("rotation", 0.0).to_radians();
    Affine::rotate(rot)
        .mul(Affine::scale(scale[0], scale[1]))
        .mul(Affine::translate(-anchor[0], -anchor[1]))
}

fn to_kurbo(a: Affine) -> kurbo::Affine {
    kurbo::Affine::new(a.0)
}

/// What says how a path is outlined.
pub const STROKE_PARAMS: &[&str] = &["stroke", "join", "cap", "dash", "dash_offset"];

/// The param that makes a path's edge uneven.
const ROUGH: &str = "rough";
/// The param that holds other states of a path's outline.
const MIX: &str = "mix";
/// The hidden param that says how cloth hangs (see [`Drape`]).
pub const DRAPE: &str = "drape";
/// Such a path that isn't drawn (its color is clear): only the light sees it.
pub const UNSEEN: &str = "drape_unseen";

/// How often a rough edge has been drawn again by `t` (`boil` times a
/// second).
fn redrawn(node: &Node, t: f64) -> u32 {
    let boil = node
        .params
        .get("boil")
        .and_then(|p| p.eval(t))
        .and_then(|v| v.first().copied())
        .unwrap_or(0.0);
    if node.params.contains_key(ROUGH) && boil > 0.0 {
        (t * boil + 1e-6).floor().rem_euclid(4096.0) as u32
    } else {
        0
    }
}

fn stroke_style(r: &Reader) -> Result<Option<kurbo::Stroke>, GeomError> {
    let width = r.num("stroke", 0.0);
    if width <= 0.0 {
        return Ok(None);
    }
    let join = match r.text("join").unwrap_or("miter") {
        "miter" => kurbo::Join::Miter,
        "round" => kurbo::Join::Round,
        "bevel" => kurbo::Join::Bevel,
        o => return Err(r.bad("join", format!("unknown join `{o}`"))),
    };
    let cap = match r.text("cap").unwrap_or("butt") {
        "butt" => kurbo::Cap::Butt,
        "round" => kurbo::Cap::Round,
        "square" => kurbo::Cap::Square,
        o => return Err(r.bad("cap", format!("unknown cap `{o}`"))),
    };
    let mut s = kurbo::Stroke::new(width).with_join(join).with_caps(cap);
    if let Some(dash) = r.node.params.get("dash").and_then(|p| p.eval(r.t))
        && !dash.is_empty()
        && dash.iter().any(|d| *d > 0.0)
    {
        s = s.with_dashes(r.num("dash_offset", 0.0), dash);
    }
    Ok(Some(s))
}

/// Whether a path is a stroke at its own time `t`: with no width it is filled.
pub fn is_stroked(node: &Node, t: f64) -> bool {
    Reader { id: "", node, t }.num("stroke", 0.0) > 0.0
}

/// More dashes along one path than this are a line.
const MOST_DASHES: f64 = 100_000.0;

/// What a path outlined in `style` fills, no further off than `fine`.
fn outlined(path: &BezPath, style: &kurbo::Stroke, fine: f64) -> Result<BezPath, Endless> {
    // (Its two sides, its joins and its ends come to several times its lines.)
    fits(path, fine * 4.0, may_come_to() / 4)?;
    if !(style.width.abs() <= LARGEST) {
        return Err(Endless);
    }
    let opts = kurbo::StrokeOpts::default();
    let draw = |style: &kurbo::Stroke| kurbo::stroke(path.iter(), style, &opts, fine);
    if style.dash_pattern.is_empty() || is_dashed(path, style) {
        return Ok(draw(style));
    }
    let mut plain = style.clone();
    plain.dash_pattern.clear();
    Ok(draw(&plain))
}

/// Whether the dashes of `style` show along `path`.
fn is_dashed(path: &BezPath, style: &kurbo::Stroke) -> bool {
    let dash = &style.dash_pattern;
    if dash.is_empty() || !dash.iter().all(|d| d.is_finite() && *d >= 0.0) {
        return false;
    }
    let long: f64 = path.segments().map(|s| s.arclen(1.0)).sum();
    long / dash.iter().sum::<f64>() * (dash.len() as f64) < MOST_DASHES
}

/// Keeps the part of `path` between fractions `a` and `b` of its length.
fn trim(path: &BezPath, a: f64, b: f64) -> Result<BezPath, Endless> {
    let (a, b) = (a.clamp(0.0, 1.0), b.clamp(0.0, 1.0));
    if a <= 0.0 && b >= 1.0 {
        return Ok(path.clone());
    }
    // (Its length is worked out before it is cut.)
    fits(path, TOLERANCE, may_come_to())?;
    let segs: Vec<kurbo::PathSeg> = path.segments().collect();
    let lens: Vec<f64> = segs.iter().map(|s| s.arclen(1e-3)).collect();
    let total: f64 = lens.iter().sum();
    let (from, to) = (a * total, b * total);
    let mut out = BezPath::new();
    let mut acc = 0.0;
    let mut last_end: Option<Point> = None;
    for (seg, len) in segs.iter().zip(&lens) {
        let (s0, s1) = (acc, acc + len);
        acc = s1;
        if s1 <= from || s0 >= to || *len <= 0.0 {
            continue;
        }
        let t0 = if from > s0 {
            seg.inv_arclen(from - s0, 1e-4)
        } else {
            0.0
        };
        let t1 = if to < s1 { seg.inv_arclen(to - s0, 1e-4) } else { 1.0 };
        let sub = seg.subsegment(t0..t1);
        if last_end.is_none_or(|p| p.distance(sub.start()) > 1e-6) {
            out.move_to(sub.start());
        }
        match sub {
            kurbo::PathSeg::Line(l) => out.line_to(l.p1),
            kurbo::PathSeg::Quad(q) => out.quad_to(q.p1, q.p2),
            kurbo::PathSeg::Cubic(c) => out.curve_to(c.p1, c.p2, c.p3),
        }
        last_end = Some(sub.end());
    }
    Ok(out)
}

fn preset_path(r: &Reader, kind: &str, fmt: &Format) -> Result<BezPath, GeomError> {
    let c = r.vecn("center", &[fmt.width as f64 / 2.0, fmt.height as f64 / 2.0]);
    let radius = r.num("radius", fmt.height as f64 / 4.0);
    if ![c[0], c[1], radius].iter().all(|v| v.abs() <= LARGEST) {
        return Err(r.endless());
    }
    let mut p = BezPath::new();
    match kind {
        "polygon" | "star" => {
            let sides = r.num("sides", if kind == "star" { 5.0 } else { 6.0 }).round().max(3.0);
            // (Before as many corners are made.)
            if !(sides <= may_come_to() as f64 / 2.0) {
                return Err(r.endless());
            }
            let sides = sides as usize;
            let inner = r.num("inner_radius", radius * 0.45);
            let n = if kind == "star" { sides * 2 } else { sides };
            for i in 0..n {
                let a = -std::f64::consts::FRAC_PI_2 + i as f64 * std::f64::consts::TAU / n as f64;
                let rr = if kind == "star" && i % 2 == 1 { inner } else { radius };
                let pt = (c[0] + rr * a.cos(), c[1] + rr * a.sin());
                if i == 0 {
                    p.move_to(pt);
                } else {
                    p.line_to(pt);
                }
            }
            p.close_path();
        }
        "circle" => p = kurbo::Circle::new((c[0], c[1]), radius).to_path(0.01),
        "line" => {
            let pts = r.vecn("points", &[0.0, 0.0, 100.0, 100.0]);
            p.move_to((pts[0], pts[1]));
            p.line_to((pts[2], pts[3]));
        }
        "polyline" | "polygon_points" => {
            let pts = r
                .node
                .params
                .get("points")
                .and_then(|p| p.eval(r.t))
                .unwrap_or_default();
            if let Some(Param::Number(corners)) = r.node.params.get(APART) {
                let one = |c: &&[f64]| c.chunks_exact(2).any(|xy| xy != &c[..2]);
                for c in pts.chunks_exact((*corners as usize).max(1) * 2).filter(one) {
                    // (All the same way round: where two overlap both are there.)
                    let mut at: Vec<Point> = c.chunks_exact(2).map(|xy| Point::new(xy[0], xy[1])).collect();
                    let around = |k: usize| at[k].to_vec2().cross(at[(k + 1) % at.len()].to_vec2());
                    if (0..at.len()).map(around).sum::<f64>() < 0.0 {
                        at.reverse();
                    }
                    p.move_to(at[0]);
                    at[1..].iter().for_each(|q| p.line_to(*q));
                    p.close_path();
                }
                return Ok(p);
            }
            for (i, xy) in pts.chunks_exact(2).enumerate() {
                if i == 0 {
                    p.move_to((xy[0], xy[1]));
                } else {
                    p.line_to((xy[0], xy[1]));
                }
            }
            if kind == "polygon_points" {
                p.close_path();
            }
        }
        o => return Err(r.bad("kind", format!("unknown path kind `{o}`"))),
    }
    Ok(p)
}

/// The hidden param of a `shape` drawn as a path: its kind.
pub const SHAPE: &str = "_shape";

/// The hidden param of `polygon_points` that are many polygons: how many corners each
/// has. (One with all of them in one place isn't there.)
pub const APART: &str = "_apart";

/// A `shape`'s outline (its stroke's center line, when it has one), where
/// its own params put it.
fn shape_path(r: &Reader, kind: &str, fmt: &Format) -> Result<BezPath, GeomError> {
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let c = r.vecn("center", &[w / 2.0, h / 2.0]);
    let sc = r.vecn("scale", &[1.0, 1.0]);
    let k = (sc[0].abs() + sc[1].abs()) / 2.0;
    let size = r.vecn("size", &[w / 4.0, w / 4.0]);
    // A stroke is inside the outline.
    let inset = r.num("stroke", 0.0).max(0.0) * k / 2.0;
    let half = [size[0] * sc[0].abs() / 2.0, size[1] * sc[1].abs() / 2.0].map(|v| (v - inset).max(0.0));
    if ![half[0], half[1], c[0], c[1]].iter().all(|v| v.abs() <= LARGEST) {
        return Err(r.endless());
    }
    let path = if kind == "rect" {
        let most = half[0].min(half[1]);
        let radius = (r.num("radius", 0.0) * k - inset).clamp(0.0, most);
        kurbo::RoundedRect::new(-half[0], -half[1], half[0], half[1], radius).to_path(0.01)
    } else {
        kurbo::Ellipse::new((0.0, 0.0), (half[0], half[1]), 0.0).to_path(0.01)
    };
    let turn = Affine::translate(c[0], c[1]).mul(Affine::rotate(r.num("rotation", 0.0).to_radians()));
    Ok(to_kurbo(turn) * path)
}

/// Builds the geometry of a `path` node under `outer` (absorbed transforms).
pub fn path(id: &str, node: &Node, fmt: &Format, t: f64, outer: Affine) -> Result<Geometry, GeomError> {
    let xf = outer.mul(placement_affine(node, t));
    let mut g = Geometry::empty();
    flatten_closed(&path_outline(id, node, fmt, t, xf)?, 1.0, 0, &mut g)
        .map_err(|_| GeomError::Endless(id.to_string()))?;
    Ok(g)
}

/// A `path` node's filled outline where `xf` puts its own space.
fn path_outline(id: &str, node: &Node, fmt: &Format, t: f64, xf: Affine) -> Result<BezPath, GeomError> {
    let r = Reader { id, node, t };
    let local = local_path(id, node, fmt, t)?;
    Ok(match stroke_style(&r)? {
        Some(style) => {
            // Stroke in local space so width scales with the transform.
            to_kurbo(xf) * outlined(&local, &style, TOLERANCE * 0.25).map_err(|_| r.endless())?
        }
        None => to_kurbo(xf) * local,
    })
}

/// A path's filled outline in its own space, not yet placed: its stroke's
/// when it has one, as fine as it needs to be at `scale` device texels per
/// unit. `hangs`: what is known of it, if only how it hangs changes.
pub fn filled_outline(
    id: &str,
    node: &Node,
    fmt: &Format,
    t: f64,
    scale: f64,
    hangs: Option<&Hanging>,
) -> Result<BezPath, GeomError> {
    let local = match hangs {
        Some(h) => h.path(id, node, fmt, t)?,
        None => local_path(id, node, fmt, t)?,
    };
    Ok(match stroke_style(&Reader { id, node, t })? {
        Some(style) => {
            // (A hundredth of a pixel: what it is made of changes between two
            // half octaves of sizes, and shows no more than that.)
            let fine = TOLERANCE * 0.025 / scale.max(1.0);
            outlined(&local, &style, fine).map_err(|_| GeomError::Endless(id.to_string()))?
        }
        None => local,
    })
}

/// A line of so many pieces that where most of it is out of the picture, no more
/// than what is seen of it is cut. It is always the same one, whatever its stroke
/// does along it.
#[derive(Debug)]
pub struct Large {
    pub line: Arc<BezPath>,
    /// What all of it is in.
    pub all: Rect,
}

impl Large {
    const PIECES: usize = 256;

    pub fn new(line: Arc<BezPath>) -> Option<Large> {
        let all = bounds(&line).filter(|_| line.elements().len() >= Large::PIECES)?;
        Some(Large { line, all })
    }

    /// That of a path. (Not of one that is always the same lines: these are cut
    /// once.)
    pub fn of(id: &str, node: &Node, fmt: &Format) -> Option<Large> {
        // (Before it is read: a piece takes two letters at least.)
        if text(node, "d")?.len() < 2 * Large::PIECES || !is_steady(node) {
            return None;
        }
        let line = local_path(id, node, fmt, 0.0).ok()?;
        let round = |k: &&str| text(node, k) == Some("round");
        let curves = !is_straight(&line) || is_stroked(node, 0.0) && ["join", "cap"].iter().any(round);
        match curves || outline_changes(node) {
            true => Large::new(Arc::new(line)),
            false => None,
        }
    }
}

/// What a path's stroke fills at some instants (its own times), in its own
/// space, cut into lines for a [`size_step`]: the same lines at each, which are
/// those it is cut into at any of them alone but for corners on its lines where
/// another has one. None when it is made of other pieces at one of them, or has
/// no stroke there. (See [`cut`] for `far`.)
///
/// It comes to nothing else than what [`filled_outline`] makes is cut to, but for
/// a hundredth of a pixel or so, much sooner. `line`: what it goes along, if that
/// is known and always the same ([`Large`]). What doesn't reach into `seen` is
/// left out.
#[allow(clippy::too_many_arguments)]
pub fn stroked<const N: usize>(
    id: &str,
    node: &Node,
    fmt: &Format,
    t: [f64; N],
    step: i32,
    far: f64,
    line: Option<&Arc<BezPath>>,
    seen: Option<Rect>,
) -> Result<Option<[Lines; N]>, GeomError> {
    let endless = |_| GeomError::Endless(id.to_string());
    let mut pens = Vec::with_capacity(N);
    for t in t {
        let Some(pen) = stroke_style(&Reader { id, node, t })? else {
            return Ok(None);
        };
        pens.push(pen);
    }
    let (size, strike) = (size_of(step), strike_size(strike_step(step)));
    let along = |k: usize| -> Result<Arc<BezPath>, GeomError> {
        let path = match line {
            Some(line) => line.clone(),
            None => Arc::new(local_path(id, node, fmt, t[k])?),
        };
        let pen = &pens[k];
        // (Its two sides, its joins and its ends come to several times its lines. Of
        // one that is hardly seen most is left out.)
        let room = if seen.is_some() { usize::MAX } else { may_come_to() / 4 };
        fits(&path, TOLERANCE * 0.1 / strike.max(1.0), room).map_err(endless)?;
        if pen.width.is_nan() || pen.width > LARGEST {
            return Err(endless(Endless));
        }
        Ok(match is_dashed(&path, pen) {
            true => Arc::new(kurbo::dash(path.iter(), pen.dash_offset, &pen.dash_pattern).collect()),
            false => path,
        })
    };
    // (Often nothing but its width changes.)
    let as_first = |k: usize| {
        let of = |k: usize| (pens[k].dash_offset, &pens[k].dash_pattern);
        (line.is_some() || is_steady(node)) && of(k) == of(0)
    };
    let first = along(0)?;
    let mut paths = vec![first.clone()];
    for k in 1..N {
        paths.push(if as_first(k) { first.clone() } else { along(k)? });
    }
    let fine = stroke::Fine {
        size,
        // (As fine for a half octave of sizes: what has no curves is the same
        // lines for all of them.)
        seam: CUT * 0.1 / strike,
        most: may_come_to(),
    };
    let (paths, pens) = (std::array::from_fn(|k| &*paths[k]), std::array::from_fn(|k| &pens[k]));
    let Some(lines) = stroke::cut::<N>(paths, pens, fine, seen).map_err(endless)? else {
        return Ok(None);
    };
    let round = pens[0].join == kurbo::Join::Round || pens[0].start_cap == kurbo::Cap::Round;
    let straight = !round && paths.iter().all(|p| is_straight(p));
    let lines = lines.map(|l| {
        let largest = l
            .iter()
            .flatten()
            .fold(0.0, |r: f64, p| r.max(p.x.abs()).max(p.y.abs()));
        Lines::of(l, straight, largest, size, far)
    });
    // (Zoomed until its numbers are too large.)
    match lines.iter().any(|l| step > l.top) {
        true => Err(endless(Endless)),
        false => Ok(Some(lines)),
    }
}

/// An outline cut into straight lines, closed, about its middle.
#[derive(Debug, Clone, Default)]
pub struct Lines {
    /// The middle of its bounds, which the lines are measured from.
    pub middle: [f64; 2],
    /// Half its bounds' size.
    pub half: [f64; 2],
    /// Start and end of each line.
    pub lines: Vec<[f32; 4]>,
    /// The outline has no curves: its lines are the same at every size.
    pub straight: bool,
    /// The lines of one so large that numbers of half the size don't do: as
    /// they are, not about the middle.
    pub exact: Vec<[Point; 2]>,
    /// The [`size_step`] above which it is too large to draw.
    pub top: i32,
    /// The largest of the path's numbers (see [`placed_within`]).
    pub reach: f64,
}

/// Cuts `path` (a filled outline in its own space) into lines fine enough
/// at `scale` device texels per unit (see [`Outline::cut`]: nothing jumps as
/// it changes its size, and it ends once curves come to `most` lines). One
/// that comes to more than `far` texels keeps them exactly, too.
pub fn cut(path: &BezPath, scale: f64, most: usize, far: f64) -> Lines {
    cut_for_view(path, scale, most, far, None)
}

/// Like [`cut`], with fewer lines outside `seen` when only part of the path is visible.
pub fn cut_for_view(path: &BezPath, scale: f64, most: usize, far: f64, seen: Option<Rect>) -> Lines {
    let mut lines = Vec::new();
    match seen {
        None => {
            cut_lines(path, scale, most, &mut |a, b| lines.push([a, b]));
        }
        Some(seen) => cut_seen(path, scale, most, seen, &mut lines),
    }
    Lines::of(lines, is_straight(path), reach(path), scale, far)
}

/// Cuts one outline at three instants, between which it changes, into the same
/// lines: each is what [`cut`] makes of it, but for corners on its lines where
/// another has one. None when it is made of other curves at one of them, or
/// comes to `most` lines or more.
pub fn cut_alike(paths: [&BezPath; 3], scale: f64, most: usize, far: f64) -> Option<[Lines; 3]> {
    let [a, b, c] = paths.map(BezPath::elements);
    if a.len() != b.len() || a.len() != c.len() {
        return None;
    }
    let mut lines: [Vec<[Point; 2]>; 3] = Default::default();
    let mut line = |from: [Point; 3], to: [Point; 3]| {
        if from != to {
            (0..3).for_each(|k| lines[k].push([from[k], to[k]]));
        }
        lines[0].len()
    };
    let (mut start, mut last, mut open) = ([Point::ZERO; 3], [Point::ZERO; 3], false);
    for ((a, b), c) in a.iter().zip(b).zip(c) {
        let mut made = 0;
        match (*a, *b, *c) {
            (PathEl::MoveTo(a), PathEl::MoveTo(b), PathEl::MoveTo(c)) => {
                if open {
                    made = line(last, start);
                }
                (start, last, open) = ([a, b, c], [a, b, c], true);
            }
            (PathEl::LineTo(a), PathEl::LineTo(b), PathEl::LineTo(c)) => {
                made = line(last, [a, b, c]);
                last = [a, b, c];
            }
            (PathEl::QuadTo(a, p), PathEl::QuadTo(b, q), PathEl::QuadTo(c, r)) => {
                let (by, to) = ([a, b, c], [p, q, r]);
                let of = std::array::from_fn(|k| Curve::new([last[k], by[k], by[k], to[k]], true));
                cut_curves(of, scale, None, &mut |_, a, b| made = line(a, b));
                last = to;
            }
            (PathEl::CurveTo(a, d, p), PathEl::CurveTo(b, e, q), PathEl::CurveTo(c, f, r)) => {
                let (by, on, to) = ([a, b, c], [d, e, f], [p, q, r]);
                let of = std::array::from_fn(|k| Curve::new([last[k], by[k], on[k], to[k]], false));
                cut_curves(of, scale, None, &mut |_, a, b| made = line(a, b));
                last = to;
            }
            (PathEl::ClosePath, PathEl::ClosePath, PathEl::ClosePath) => {
                made = line(last, start);
                (last, open) = (start, false);
            }
            _ => return None,
        }
        if made >= most {
            return None;
        }
    }
    if open {
        line(last, start);
    }
    let [a, b, c] = lines;
    let of = |k: usize, l| Lines::of(l, is_straight(paths[k]), reach(paths[k]), scale, far);
    Some([of(0, a), of(1, b), of(2, c)])
}

impl Lines {
    /// The `lines` that an outline was cut into at `scale` (see [`cut`]): whether
    /// it has no curves, and the largest of its numbers.
    fn of(lines: Vec<[Point; 2]>, straight: bool, largest: f64, scale: f64, far: f64) -> Lines {
        let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
        for p in lines.iter().flatten() {
            b = [b[0].min(p.x), b[1].min(p.y), b[2].max(p.x), b[3].max(p.y)];
        }
        let top = top_step(largest);
        if lines.is_empty() || !b.iter().all(|v| v.is_finite()) {
            return Lines {
                straight,
                top,
                reach: largest,
                ..Default::default()
            };
        }
        let middle = [(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0];
        let at = |p: &Point| [(p.x - middle[0]) as f32, (p.y - middle[1]) as f32];
        let half = [(b[2] - b[0]) / 2.0, (b[3] - b[1]) / 2.0];
        Lines {
            middle,
            half,
            straight,
            top,
            reach: largest,
            lines: lines
                .iter()
                .map(|[a, b]| {
                    let (a, b) = (at(a), at(b));
                    [a[0], a[1], b[0], b[1]]
                })
                .collect(),
            exact: match (half[0] + half[1]) * 2.0 * scale > far {
                true => lines,
                false => Vec::new(),
            },
        }
    }
}

/// A path's outline in its own space: morphed, trimmed, roughened and hung, not
/// yet stroked or placed.
pub fn local_path(id: &str, node: &Node, fmt: &Format, t: f64) -> Result<BezPath, GeomError> {
    let local = drawn_path(id, node, fmt, t)?;
    Ok(match drape(node, t) {
        Some(d) => d.over(&local),
        None => local,
    })
}

/// How a path hangs that is cloth over a figure's legs.
fn drape(node: &Node, t: f64) -> Option<Drape> {
    let d = Drape::of(&node.params.get(DRAPE)?.eval(t)?)?;
    Some(match node.params.contains_key(UNSEEN) {
        true => d.unseen(),
        false => d,
    })
}

/// What is known of a path whose outline changes in nothing but how it hangs: the
/// same at all times.
#[derive(Debug, Default)]
pub struct Hanging {
    /// As it is drawn, before it hangs.
    drawn: OnceLock<BezPath>,
    /// The cloth it is (none: too large to be), for the drape it had last.
    cloth: Mutex<Option<Arc<Cloth>>>,
}

impl Hanging {
    /// None when it hangs always the same, or more of it changes.
    pub fn of(node: &Node) -> Option<Hanging> {
        let drawn = text(node, "d").is_some() && !node.params.contains_key(SHAPE) && !boils(node);
        let mut changes = outlined_by(node).map(|(k, _)| k.as_str());
        (drawn && changes.next() == Some(DRAPE) && changes.next().is_none()).then(Default::default)
    }

    /// Its outline, as [`local_path`] has it.
    fn path(&self, id: &str, node: &Node, fmt: &Format, t: f64) -> Result<BezPath, GeomError> {
        let drawn = match self.drawn.get() {
            Some(d) => d,
            None => {
                let drawn = drawn_path(id, node, fmt, t)?;
                self.drawn.get_or_init(|| drawn)
            }
        };
        let Some(d) = drape(node, t) else {
            return Ok(drawn.clone());
        };
        let last = self.cloth.lock().unwrap().clone();
        let cloth = match last.filter(|c| c.is_for(&d)) {
            Some(c) => c,
            None => {
                let Some(c) = Cloth::of(&d, drawn) else {
                    return Ok(drawn.clone());
                };
                let c = Arc::new(c);
                *self.cloth.lock().unwrap() = Some(c.clone());
                c
            }
        };
        Ok(d.hang(&cloth))
    }
}

/// A path's outline as [`local_path`] has it, before it hangs.
fn drawn_path(id: &str, node: &Node, fmt: &Format, t: f64) -> Result<BezPath, GeomError> {
    let r = Reader { id, node, t };
    let local = match (r.text("d"), r.text("kind")) {
        _ if r.text(SHAPE).is_some() => shape_path(&r, r.text(SHAPE).unwrap_or_default(), fmt)?,
        (Some(d), _) => r.svg("d", d)?,
        (None, Some(kind)) => preset_path(&r, kind, fmt)?,
        (None, None) => return Err(r.bad("d", "path needs `d` (SVG path data) or `kind`")),
    };
    // (Before its length is measured, or its edge is worked on.)
    let local = r.drawn(local)?;
    let plain = node.params.contains_key(MIX).then(|| local.clone());
    // Shape morphing toward `to` (another path's data).
    let local = match r.text("to") {
        // Several targets (`|`-separated): `morph` runs 0..n through them.
        Some(to) => {
            // Only the two shapes `morph` is between are parsed.
            let n = to.matches('|').count() + 2;
            let m = r.num("morph", 0.0).clamp(0.0, (n - 1) as f64);
            let k = (m.floor() as usize).min(n - 2);
            let f = m - k as f64;
            let shape = |i: usize| -> Result<BezPath, GeomError> {
                if i == 0 {
                    return Ok(local.clone());
                }
                let part = to.split('|').nth(i - 1).unwrap_or("");
                r.drawn(r.svg("to", part.trim())?)
            };
            let data = |i: usize| match i {
                0 => r.text("d"),
                i => to.split('|').nth(i - 1),
            };
            let same = |(a, b): (&str, &str)| same_commands(a, b);
            if f <= 0.0 {
                shape(k)?
            } else {
                morph(
                    &shape(k)?,
                    &shape(k + 1)?,
                    f,
                    data(k).zip(data(k + 1)).is_some_and(same),
                )
            }
        }
        None => local,
    };
    // Other states of the outline, all at once, each by its own amount.
    let local = match (plain, r.text(MIX)) {
        (Some(plain), Some(mix)) => {
            let by = r.vecn("mix_by", &vec![0.0; mix.matches('|').count() + 1]);
            let mut out = local;
            for (k, (state_of, by)) in mix.split('|').zip(by.iter()).enumerate() {
                if *by == 0.0 {
                    continue;
                }
                let state = r.svg(MIX, state_of.trim())?;
                out = add_state(&out, &plain, &state, *by).ok_or_else(|| {
                    r.bad(
                        MIX,
                        format!(
                            "shape {} isn't built like `d`: write it with the same commands in the same order, only the points moved{}",
                            k + 1,
                            match (alike(&plain, &state), r.text("d").is_some_and(|d| same_commands(d, state_of))) {
                                (true, _) => " (`to` has to be, too)",
                                // (Those have the same commands: it is the arcs that differ.)
                                (_, true) => ", and its arcs as curves (an arc is as many as its size and sweep ask for)",
                                _ => "",
                            }
                        ),
                    )
                })?;
            }
            r.drawn(out)?
        }
        _ => local,
    };
    let local = trim(&local, r.num("trim_start", 0.0), r.num("trim_end", 1.0)).map_err(|_| r.endless())?;
    Ok(match node.params.contains_key(ROUGH) {
        true => {
            let v = r.vecn(ROUGH, &[0.0, 14.0]);
            // (One number is how far; `vecn` would spread it over both.)
            let one = node.params[ROUGH].eval(t).is_some_and(|v| v.len() == 1);
            crate::rough::rough(&local, v[0], if one { 14.0 } else { v[1] }, redrawn(node, t))
        }
        false => local,
    })
}

/// The variable-font instance for a `text` node: `weight` drives the
/// `wght` axis (so weight animates smoothly), the optical size axis follows
/// the type's size in px (as browsers do: display cuts for big type, sturdy
/// ones for small), `variations` sets axes by tag (`"wdth=80, opsz=144"`),
/// and `axis_<tag>` params set one axis each, animatable (`axis_wdth`,
/// `axis_SOFT`). Values are clamped to the font's ranges; static fonts get
/// none.
fn font_variations(
    r: &Reader,
    fonts: &mut Fonts,
    font: fontdb::ID,
    weight: f64,
    size: f64,
) -> Result<Variations, GeomError> {
    let axes = fonts.axes(font).map_err(|e| r.bad("font", e))?;
    if axes.is_empty() {
        return Ok(Vec::new());
    }
    let mut set: Vec<([u8; 4], f64)> = Vec::new();
    if axes.iter().any(|a| &a.0 == b"wght") {
        set.push((*b"wght", weight));
    }
    if axes.iter().any(|a| &a.0 == b"opsz") {
        set.push((*b"opsz", size));
    }
    let tag_of = |s: &str| -> Option<[u8; 4]> {
        let b = s.trim().as_bytes();
        (!b.is_empty() && b.len() <= 4).then(|| std::array::from_fn(|i| *b.get(i).unwrap_or(&b' ')))
    };
    if let Some(spec) = r.text("variations") {
        for part in spec.split(',').filter(|p| !p.trim().is_empty()) {
            let (tag, value) = part
                .split_once('=')
                .and_then(|(t, v)| Some((tag_of(t)?, v.trim().parse::<f64>().ok()?)))
                .ok_or_else(|| r.bad("variations", format!("`{part}` is not tag=value")))?;
            set.push((tag, value));
        }
    }
    for (name, _) in r.node.params.iter().filter(|(k, _)| k.starts_with("axis_")) {
        let tag = tag_of(&name[5..]).ok_or_else(|| r.bad(name, "axis tags are 1-4 characters"))?;
        let def = axes.iter().find(|a| a.0 == tag).map(|a| a.2 as f64).unwrap_or(0.0);
        set.push((tag, r.num(name, def)));
    }
    let mut out: Variations = Vec::new();
    for (tag, value) in set {
        let Some(axis) = axes.iter().find(|a| a.0 == tag) else {
            continue;
        };
        let v = (value as f32).clamp(axis.1, axis.3);
        out.retain(|x| x.tag.to_bytes() != tag);
        out.push(rustybuzz::Variation {
            tag: rustybuzz::ttf_parser::Tag::from_bytes(&tag),
            value: v,
        });
    }
    Ok(out)
}

/// Text params evaluated per glyph at its staggered time.
const GLYPH_ANIMATORS: [&str; 4] = ["glyph_offset", "glyph_scale", "glyph_rotation", "glyph_opacity"];

/// Closed polylines of a path's subpaths (none if it is too large to draw).
fn polylines(p: &BezPath) -> Vec<Vec<Point>> {
    let mut out: Vec<Vec<Point>> = Vec::new();
    if fits(p, 0.2, may_come_to()).is_err() {
        return out;
    }
    let mut cur: Vec<Point> = Vec::new();
    kurbo::flatten(p.iter(), 0.2, |el| match el {
        PathEl::MoveTo(q) => {
            if cur.len() > 1 {
                out.push(std::mem::take(&mut cur));
            }
            cur.clear();
            cur.push(q);
        }
        PathEl::LineTo(q) => cur.push(q),
        PathEl::ClosePath => {
            if cur.len() > 1 {
                out.push(std::mem::take(&mut cur));
            }
        }
        _ => {}
    });
    if cur.len() > 1 {
        out.push(cur);
    }
    out
}

/// The lines of SVG path data `d`, one per subpath; a closed one ends where
/// it began.
pub fn outline(d: &str) -> Result<Vec<Vec<[f64; 2]>>, String> {
    let large = || format!("it is too large to draw (a number beyond {LARGEST}, or more than {MOST_EDGE} lines)");
    let path = read_path(d).map_err(|e| match e {
        PathTrouble::Endless => large(),
        PathTrouble::Invalid(e) => e,
    })?;
    if fits(&path, 0.2, MOST_EDGE).is_err() {
        return Err(large());
    }
    let mut out: Vec<Vec<[f64; 2]>> = Vec::new();
    kurbo::flatten(path.iter(), 0.2, |el| match (el, out.last_mut()) {
        (PathEl::MoveTo(q), _) => out.push(vec![[q.x, q.y]]),
        (PathEl::LineTo(q), Some(line)) => line.push([q.x, q.y]),
        (PathEl::ClosePath, Some(line)) => line.push(line[0]),
        _ => {}
    });
    out.retain(|line| line.len() > 1);
    Ok(out)
}

fn signed_area(c: &[Point]) -> f64 {
    (0..c.len())
        .map(|i| {
            let (a, b) = (c[i], c[(i + 1) % c.len()]);
            a.x * b.y - b.x * a.y
        })
        .sum::<f64>()
        / 2.0
}

/// `n` points evenly spaced along the closed polyline.
fn resample(c: &[Point], n: usize) -> Vec<Point> {
    let len: Vec<f64> = (0..c.len()).map(|i| c[i].distance(c[(i + 1) % c.len()])).collect();
    let total: f64 = len.iter().sum::<f64>().max(1e-9);
    let mut out = Vec::with_capacity(n);
    let (mut seg, mut acc) = (0usize, 0.0f64);
    for k in 0..n {
        let target = total * k as f64 / n as f64;
        while seg < c.len() - 1 && acc + len[seg] < target {
            acc += len[seg];
            seg += 1;
        }
        let u = if len[seg] > 0.0 {
            ((target - acc) / len[seg]).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out.push(c[seg].lerp(c[(seg + 1) % c.len()], u));
    }
    out
}

/// Whether two paths have the same commands in the same order.
fn alike(a: &BezPath, b: &BezPath) -> bool {
    let (a, b) = (a.elements(), b.elements());
    let same = |(x, y): (&PathEl, &PathEl)| std::mem::discriminant(x) == std::mem::discriminant(y);
    a.len() == b.len() && a.iter().zip(b).all(same)
}

/// `path` with each point moved by what moves `plain`'s to `state`'s, `by`
/// times. None unless the three are built alike.
fn add_state(path: &BezPath, plain: &BezPath, state: &BezPath, by: f64) -> Option<BezPath> {
    if !alike(path, plain) || !alike(plain, state) {
        return None;
    }
    let l = |p: Point, a: Point, b: Point| p + (b - a) * by;
    let mut out = BezPath::new();
    for ((p, a), b) in path.elements().iter().zip(plain.elements()).zip(state.elements()) {
        match (*p, *a, *b) {
            (PathEl::MoveTo(p), PathEl::MoveTo(a), PathEl::MoveTo(b)) => out.move_to(l(p, a, b)),
            (PathEl::LineTo(p), PathEl::LineTo(a), PathEl::LineTo(b)) => out.line_to(l(p, a, b)),
            (PathEl::QuadTo(p, p1), PathEl::QuadTo(a, a1), PathEl::QuadTo(b, b1)) => {
                out.quad_to(l(p, a, b), l(p1, a1, b1))
            }
            (PathEl::CurveTo(p, p1, p2), PathEl::CurveTo(a, a1, a2), PathEl::CurveTo(b, b1, b2)) => {
                out.curve_to(l(p, a, b), l(p1, a1, b1), l(p2, a2, b2))
            }
            _ => out.close_path(),
        }
    }
    Some(out)
}

/// Whether two paths' data have the same commands in the same order, whatever
/// their numbers. (As paths they may still not be alike: an arc becomes as many
/// curves as its size and its sweep ask for.)
fn same_commands(a: &str, b: &str) -> bool {
    fn of(d: &str) -> impl Iterator<Item = u8> + '_ {
        let letters = d.bytes().map(|c| c.to_ascii_lowercase());
        letters.filter(|c| c.is_ascii_lowercase() && *c != b'e')
    }
    of(a).eq(of(b))
}

/// How far a contour goes to become another: what the corners of its bounds
/// move by, squared.
fn moves(a: &[Point], b: &[Point]) -> f64 {
    let bounds = |c: &[Point]| {
        let first = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
        c.iter().fold(first, |b, p| {
            [b[0].min(p.x), b[1].min(p.y), b[2].max(p.x), b[3].max(p.y)]
        })
    };
    bounds(a).iter().zip(bounds(b)).map(|(a, b)| (a - b) * (a - b)).sum()
}

/// The contours of two paths, paired: in the order they are written if that is
/// the `same` in both, or if it moves them less than the largest to the largest.
fn paired(a: &BezPath, b: &BezPath, same: bool) -> [Vec<Vec<Point>>; 2] {
    let written = [polylines(a), polylines(b)];
    let as_many = written[0].len() == written[1].len();
    if as_many && (same || written[0].len() < 2) {
        return written;
    }
    let by_size = written.clone().map(|mut v| {
        v.sort_by(|x, y| signed_area(y).abs().total_cmp(&signed_area(x).abs()));
        v
    });
    let far = |[a, b]: &[Vec<Vec<Point>>; 2]| a.iter().zip(b).map(|(a, b)| moves(a, b)).sum::<f64>();
    if as_many && far(&written) <= far(&by_size) {
        written
    } else {
        by_size
    }
}

/// Two contours that become one another, a point of each to each of the other's.
type Lined = Vec<[Point; 2]>;

/// The contours of `a` and `b`, paired (see [`paired`]; missing partners grow
/// from a point), resampled to matching point counts, wound the same way and
/// rotated to line up. (That is a lot of work, and the same at every moment of
/// a morph: the last ones are remembered.)
fn lined_up(a: &BezPath, b: &BezPath, same: bool) -> Arc<Vec<Lined>> {
    static LINED: LazyLock<Made<Arc<Vec<Lined>>>> = LazyLock::new(Default::default);
    let mut key = LINED.key.build_hasher();
    for path in [a, b] {
        path.elements().len().hash(&mut key);
        for e in path.elements() {
            std::mem::discriminant(e).hash(&mut key);
            let points: &[Point] = match e {
                PathEl::MoveTo(p) | PathEl::LineTo(p) => &[*p],
                PathEl::QuadTo(p, q) => &[*p, *q],
                PathEl::CurveTo(p, q, r) => &[*p, *q, *r],
                PathEl::ClosePath => &[],
            };
            points.iter().for_each(|p| [p.x, p.y].map(f64::to_bits).hash(&mut key));
        }
    }
    // (One that is too large for this thread is nothing.)
    (same, may_come_to()).hash(&mut key);
    let key = key.finish();
    if let Some(known) = LINED.get(key) {
        return known;
    }
    let [ca, cb] = paired(a, b, same);
    let centroid = |c: &[Point]| {
        let n = c.len().max(1) as f64;
        Point::new(
            c.iter().map(|p| p.x).sum::<f64>() / n,
            c.iter().map(|p| p.y).sum::<f64>() / n,
        )
    };
    let line_up = |i: usize| {
        let (pa, pb) = match (ca.get(i), cb.get(i)) {
            (Some(x), Some(y)) => (x.clone(), y.clone()),
            (Some(x), None) => (x.clone(), vec![centroid(x); 3]),
            (None, Some(y)) => (vec![centroid(y); 3], y.clone()),
            (None, None) => unreachable!(),
        };
        let perim = |c: &[Point]| (0..c.len()).map(|k| c[k].distance(c[(k + 1) % c.len()])).sum::<f64>();
        let n = ((perim(&pa).max(perim(&pb)) / 3.0) as usize).clamp(48, 600);
        let ra = resample(&pa, n);
        let mut rb = resample(&pb, n);
        if signed_area(&ra) * signed_area(&rb) < 0.0 {
            rb.reverse();
        }
        // The rotation of b that best lines up with a.
        let step = (n / 120).max(1);
        let cost = |o: usize| {
            (0..n)
                .step_by(step)
                .map(|k| ra[k].distance_squared(rb[(k + o) % n]))
                .sum::<f64>()
        };
        let best = (0..n)
            .step_by(step)
            .map(|o| (cost(o), o))
            .min_by(|x, y| x.0.total_cmp(&y.0))
            .map_or(0, |b| b.1);
        (0..n).map(|k| [ra[k], rb[(k + best) % n]]).collect::<Lined>()
    };
    let all: Arc<Vec<Lined>> = Arc::new((0..ca.len().max(cb.len())).map(line_up).collect());
    LINED.keep(key, all.clone(), all.iter().map(|c| 2 * c.len()).sum());
    all
}

/// Morphs `a` into `b` at `m` (0..1): their contours line up (see
/// [`lined_up`]), and are blended. `same`: they are written with the same
/// commands.
pub fn morph(a: &BezPath, b: &BezPath, m: f64, same: bool) -> BezPath {
    if m <= 0.0 {
        return a.clone();
    }
    if m >= 1.0 {
        return b.clone();
    }
    // Paths built alike interpolate point for point: exact, and how Lottie
    // and most editors morph.
    let (ea, eb) = (a.elements(), b.elements());
    if alike(a, b) {
        let l = |p: Point, q: Point| p.lerp(q, m);
        let mut out = BezPath::new();
        for (x, y) in ea.iter().zip(eb) {
            match (x, y) {
                (PathEl::MoveTo(p), PathEl::MoveTo(q)) => out.move_to(l(*p, *q)),
                (PathEl::LineTo(p), PathEl::LineTo(q)) => out.line_to(l(*p, *q)),
                (PathEl::QuadTo(p1, p2), PathEl::QuadTo(q1, q2)) => out.quad_to(l(*p1, *q1), l(*p2, *q2)),
                (PathEl::CurveTo(p1, p2, p3), PathEl::CurveTo(q1, q2, q3)) => {
                    out.curve_to(l(*p1, *q1), l(*p2, *q2), l(*p3, *q3))
                }
                _ => out.close_path(),
            }
        }
        return out;
    }
    let mut out = BezPath::new();
    for contour in lined_up(a, b, same).iter() {
        for (k, [p, q]) in contour.iter().enumerate() {
            let p = p.lerp(*q, m);
            if k == 0 {
                out.move_to(p);
            } else {
                out.line_to(p);
            }
        }
        out.close_path();
    }
    out
}

/// Glyph outlines of a `text` node, positioned in output space (laid out,
/// revealed, stroked), each with its reveal weight.
/// Paths of a text node, each with its weight (reveal and glyph opacity)
/// and color group, and the colors of the groups (see [`Geometry::groups`]).
pub type TextPaths = (Vec<(BezPath, f32, u32)>, Vec<Option<[f32; 4]>>);

/// At most this many differently colored layers in one text node; more
/// colors share the last.
const MAX_GROUPS: usize = 16;

/// The style of a run of rich text, resolved to a face.
#[derive(Clone)]
struct RunStyle {
    font: fontdb::ID,
    size: f64,
    vars: Variations,
    /// Synthetic oblique (tangent of the slant) for an italic the face lacks.
    slant: f64,
    /// Linear straight alpha; None is the node's own color.
    color: Option<[f32; 4]>,
    highlight: Option<[f32; 4]>,
    underline: f64,
    underline_color: Option<[f32; 4]>,
    rise: f64,
    /// How much of the highlight and underline is drawn, from the left.
    draw: f64,
}

/// A style before resolution: what the node, the `em_*` params or a span
/// set (unset fields inherit).
#[derive(Clone, Default)]
struct StyleSpec {
    font: Option<String>,
    weight: Option<f64>,
    italic: Option<bool>,
    size: Option<f64>,
    color: Option<[f32; 4]>,
    highlight: Option<[f32; 4]>,
    underline: Option<f64>,
    underline_color: Option<[f32; 4]>,
    rise: Option<f64>,
    draw: Option<f64>,
}

impl StyleSpec {
    fn over(&self, o: &StyleSpec) -> StyleSpec {
        StyleSpec {
            font: o.font.clone().or_else(|| self.font.clone()),
            weight: o.weight.or(self.weight),
            italic: o.italic.or(self.italic),
            size: o.size.or(self.size),
            color: o.color.or(self.color),
            highlight: o.highlight.or(self.highlight),
            underline: o.underline.or(self.underline),
            underline_color: o.underline_color.or(self.underline_color),
            rise: o.rise.or(self.rise),
            draw: o.draw.or(self.draw),
        }
    }
}

/// Attributes a `[text]{...}` span takes.
pub const SPAN_ATTRS: &[&str] = &[
    "color",
    "font",
    "weight",
    "style",
    "size",
    "highlight",
    "underline",
    "underline_color",
    "rise",
    "draw",
];

fn linear_color(c: [f64; 4]) -> [f32; 4] {
    let l = |x: f64| crate::srgb_to_linear(x) as f32;
    [l(c[0]), l(c[1]), l(c[2]), c[3].clamp(0.0, 1.0) as f32]
}

impl Reader<'_> {
    /// A color param as linear straight alpha.
    fn color(&self, name: &str) -> Result<Option<[f32; 4]>, GeomError> {
        let c = match self.node.params.get(name) {
            None => return Ok(None),
            Some(Param::Text(s)) => crate::parse_hex(s)
                .ok_or_else(|| self.bad(name, format!("`{s}` is not a #rgb, #rrggbb or #rrggbbaa color")))?,
            Some(p) => {
                let v = p.eval(self.t).unwrap_or_default();
                match v.len() {
                    3 => [v[0], v[1], v[2], 1.0],
                    4 => [v[0], v[1], v[2], v[3]],
                    _ => return Err(self.bad(name, "color needs 3 or 4 components")),
                }
            }
        };
        Ok(Some(linear_color(c)))
    }
    fn opt(&self, name: &str) -> Option<f64> {
        self.node.params.contains_key(name).then(|| self.num(name, 0.0))
    }
}

/// The emphasis style of `*words*`: the `em_*` params, or italic when
/// none is set.
fn em_spec(r: &Reader) -> Result<StyleSpec, GeomError> {
    let set = r.node.params.keys().any(|k| k.starts_with("em_"));
    Ok(StyleSpec {
        font: r.text("em_font").map(String::from),
        weight: r.opt("em_weight"),
        italic: match r.text("em_style") {
            Some(s) => Some(s == "italic"),
            None if !set => Some(true),
            None => None,
        },
        size: r.opt("em_size"),
        color: r.color("em_color")?,
        highlight: r.color("em_highlight")?,
        underline: r.opt("em_underline"),
        underline_color: r.color("em_underline_color")?,
        rise: r.opt("em_rise"),
        draw: r.opt("em_draw"),
    })
}

fn attr_spec(r: &Reader, a: &std::collections::BTreeMap<String, String>) -> Result<StyleSpec, GeomError> {
    if let Some(k) = a.keys().find(|k| !SPAN_ATTRS.contains(&k.as_str())) {
        return Err(r.bad(
            "text",
            format!("unknown span attribute `{k}` ({})", SPAN_ATTRS.join(", ")),
        ));
    }
    let num = |k: &str| -> Result<Option<f64>, GeomError> {
        a.get(k)
            .map(|v| {
                v.parse::<f64>()
                    .map_err(|_| r.bad("text", format!("span `{k}={v}` is not a number")))
            })
            .transpose()
    };
    let col = |k: &str| -> Result<Option<[f32; 4]>, GeomError> {
        a.get(k)
            .map(|v| {
                crate::parse_hex(v).map(linear_color).ok_or_else(|| {
                    r.bad(
                        "text",
                        format!("span `{k}={v}` is not a #rgb, #rrggbb or #rrggbbaa color"),
                    )
                })
            })
            .transpose()
    };
    Ok(StyleSpec {
        font: a.get("font").cloned(),
        weight: match a.get("weight").map(String::as_str) {
            Some("bold") => Some(700.0),
            Some("regular" | "normal") => Some(400.0),
            _ => num("weight")?,
        },
        italic: a.get("style").map(|s| s == "italic"),
        size: num("size")?,
        color: col("color")?,
        highlight: col("highlight")?,
        // A bare `underline` is a hairline sized to the type.
        underline: match a.get("underline").map(String::as_str) {
            Some("true") => Some(-1.0),
            _ => num("underline")?,
        },
        underline_color: col("underline_color")?,
        rise: num("rise")?,
        draw: num("draw")?,
    })
}

/// A text node's content as styled runs.
struct Rich {
    plain: String,
    /// (start, end, style) byte ranges of `plain`, in order.
    runs: Vec<(usize, usize, usize)>,
    /// Style 0 is the node's own.
    styles: Vec<RunStyle>,
    features: Vec<rustybuzz::Feature>,
    ascent: f64,
    descent: f64,
    size: f64,
}

impl Rich {
    /// Glyphs of `plain[a..b]` laid out on one line, with their styles.
    fn shape(&self, fonts: &mut Fonts, a: usize, b: usize) -> Result<(Vec<(LineGlyph, usize)>, f64), String> {
        let mut out: Vec<(LineGlyph, usize)> = Vec::new();
        let mut pen = 0.0;
        // Styled spans of a right-to-left line run from its right.
        let rtl = fonts.reads_rtl(&self.plain[a..b]);
        let order: Vec<&(usize, usize, usize)> = if rtl {
            self.runs.iter().rev().collect()
        } else {
            self.runs.iter().collect()
        };
        for &&(rs, re, si) in &order {
            let (s, e) = (rs.max(a), re.min(b));
            if s >= e {
                continue;
            }
            let st = &self.styles[si];
            let (glyphs, adv) = fonts.layout(st.font, &self.plain[s..e], st.size, &self.features, &st.vars)?;
            let (track, unit) = out.last().map_or((0, 0), |(g, _)| (g.track + 1, g.unit + 1));
            for mut g in glyphs {
                g.x += pen;
                g.cluster += s;
                g.track += track;
                g.unit += unit;
                out.push((g, si));
            }
            pen += adv;
        }
        Ok((out, pen))
    }
}

/// The text a node sets, with markup parsed into spans (`markup: false`
/// turns parsing off).
fn rich_content(r: &Reader) -> (String, Vec<crate::markup::Span>) {
    let raw = number_content(r).unwrap_or_else(|| r.text("text").unwrap_or("").to_string());
    let on = !matches!(r.node.params.get("markup"), Some(Param::Bool(false)));
    let (plain, mut spans) = if on && crate::markup::has_markup(&raw) {
        crate::markup::parse(&raw)
    } else {
        (raw, Vec::new())
    };
    let Some(p) = r
        .node
        .params
        .get("scramble")
        .and_then(|p| p.eval(r.t))
        .and_then(|v| v.first().copied())
    else {
        return (plain, spans);
    };
    // Scrambling swaps characters in place; spans follow them.
    let s = scramble(&plain, p, r);
    if !spans.is_empty() && s.len() != plain.len() {
        let bytes: Vec<usize> = s.char_indices().map(|(i, _)| i).chain([s.len()]).collect();
        let at = |b: usize| bytes[plain[..b].chars().count()];
        for sp in &mut spans {
            (sp.start, sp.end) = (at(sp.start), at(sp.end));
        }
    }
    (s, spans)
}

/// What a `text` node shows at `t`, markup removed (for reading checks).
pub fn display_text(node: &Node, t: f64) -> String {
    rich_content(&Reader { id: "", node, t }).0
}

/// Resolves a node's styled runs: `r` reads styles, `content` the text
/// (counters read it on the frame).
fn rich(r: &Reader, content: &Reader, fonts: &mut Fonts, base: &Path) -> Result<Rich, GeomError> {
    let (plain, spans) = rich_content(content);
    let size = r.num("size", 64.0);
    let base_spec = StyleSpec {
        font: Some(r.text("font").unwrap_or("").to_string()),
        weight: Some(r.num("weight", 400.0)),
        italic: Some(r.text("style") == Some("italic")),
        size: Some(size),
        rise: Some(0.0),
        draw: Some(1.0),
        ..Default::default()
    };
    let em = if spans.iter().any(|s| s.style == crate::markup::Style::Em) {
        Some(em_spec(r)?)
    } else {
        None
    };
    let resolve = |spec: &StyleSpec, fonts: &mut Fonts| -> Result<RunStyle, GeomError> {
        let weight = spec.weight.unwrap_or(400.0).clamp(1.0, 1000.0);
        let italic = spec.italic.unwrap_or(false);
        let name = spec.font.as_deref().unwrap_or("");
        let field = if spec.font == base_spec.font { "font" } else { "text" };
        let font = fonts
            .resolve(name, weight as u16, italic, base)
            .map_err(|e| r.bad(field, e))?;
        let size = spec.size.unwrap_or(size);
        let vars = font_variations(r, fonts, font, weight, size)?;
        Ok(RunStyle {
            font,
            size,
            vars,
            slant: if italic && !fonts.is_italic(font) { 0.2 } else { 0.0 },
            color: spec.color,
            highlight: spec.highlight,
            underline: match spec.underline {
                Some(v) if v < 0.0 => (size * 0.06).max(1.0),
                Some(v) => v,
                None => 0.0,
            },
            underline_color: spec.underline_color,
            rise: spec.rise.unwrap_or(0.0),
            draw: spec.draw.unwrap_or(1.0).clamp(0.0, 1.0),
        })
    };
    let mut styles = vec![resolve(&base_spec, fonts)?];
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    if spans.is_empty() {
        runs.push((0, plain.len(), 0));
    } else {
        let mut cuts: Vec<usize> = spans.iter().flat_map(|s| [s.start, s.end]).collect();
        cuts.extend([0, plain.len()]);
        cuts.sort_unstable();
        cuts.dedup();
        let mut keys: Vec<Vec<usize>> = vec![Vec::new()];
        for w in cuts.windows(2) {
            let (a, b) = (w[0], w[1]);
            // Spans covering this piece, outermost first.
            let mut cover: Vec<usize> = (0..spans.len())
                .filter(|&i| spans[i].start <= a && spans[i].end >= b)
                .collect();
            cover.sort_by_key(|&i| std::cmp::Reverse(spans[i].end - spans[i].start));
            let si = match keys.iter().position(|k| *k == cover) {
                Some(si) => si,
                None => {
                    let mut spec = base_spec.clone();
                    for &i in &cover {
                        let s = match &spans[i].style {
                            crate::markup::Style::Em => em.clone().unwrap_or_default(),
                            crate::markup::Style::Attrs(a) => attr_spec(r, a)?,
                        };
                        spec = spec.over(&s);
                    }
                    styles.push(resolve(&spec, fonts)?);
                    keys.push(cover);
                    keys.len() - 1
                }
            };
            match runs.last_mut() {
                Some(last) if last.2 == si && last.1 == a => last.1 = b,
                _ => runs.push((a, b, si)),
            }
        }
    }
    let m = fonts.metrics(styles[0].font).map_err(|e| r.bad("font", e))?;
    let scale = size / m.units_per_em as f64;
    Ok(Rich {
        plain,
        runs,
        styles,
        features: text_features(r),
        ascent: m.ascender as f64 * scale,
        descent: -m.descender as f64 * scale,
        size,
    })
}

pub fn text_paths(
    id: &str,
    node: &Node,
    fmt: &Format,
    t: f64,
    outer: Affine,
    fonts: &mut Fonts,
    base: &Path,
) -> Result<TextPaths, GeomError> {
    layout_text(id, node, fmt, t, text_place(id, node, t, outer), 1.0, fonts, base).map(|(paths, _, _)| paths)
}

/// A text node's glyph outlines and colors ([`text_paths`]) and its color
/// glyphs (emoji bitmaps), under `outer`.
pub fn text_layout(
    id: &str,
    node: &Node,
    fmt: &Format,
    t: f64,
    outer: Affine,
    fonts: &mut Fonts,
    base: &Path,
) -> Result<(TextPaths, Vec<GlyphImage>), GeomError> {
    layout_text(id, node, fmt, t, text_place(id, node, t, outer), 1.0, fonts, base)
        .map(|(paths, images, _)| (paths, images))
}

/// Where `outer` puts a text's own space.
fn text_place(id: &str, node: &Node, t: f64, outer: Affine) -> Affine {
    outer.mul(placement(&Reader { id, node, t }, [0.0, 0.0]))
}

/// [`text_layout`] where `xf` puts the text's own space, seen at `seen` times
/// the size that gives it, and the glyph units laid out (what `reveal`
/// counts).
fn layout_text(
    id: &str,
    node: &Node,
    fmt: &Format,
    t: f64,
    xf: Affine,
    seen: f64,
    fonts: &mut Fonts,
    base: &Path,
) -> Result<(TextPaths, Vec<GlyphImage>, usize), GeomError> {
    let r = Reader { id, node, t };
    // Counters change digits, they do not move: read the number on the
    // frame (motion-blur samples share it), so digits never smear.
    let on_frame = Reader {
        id,
        node,
        t: (t * fmt.fps).round() / fmt.fps,
    };
    let rich = rich(&r, &on_frame, fonts, base)?;
    let plain = rich.plain.as_str();
    let size = rich.size;
    let line_height = r.num("line_height", 1.2) * size * fonts.script_leading(plain);
    let tracking = r.num("tracking", 0.0);
    let wrap = r
        .node
        .params
        .get("width")
        .and_then(|p| p.eval(t))
        .and_then(|v| v.first().copied());

    // Break into lines (byte ranges of the plain text): explicit newlines,
    // then greedy wrapping at Unicode line-break opportunities when a width
    // is set.
    let mut lines: Vec<(usize, usize)> = Vec::new();
    let mut para_start = 0;
    for para in plain.split('\n') {
        let p0 = para_start;
        para_start += para.len() + 1;
        let Some(width) = wrap else {
            lines.push((p0, p0 + para.len()));
            continue;
        };
        let mut start = 0;
        let mut last_ok: Option<usize> = None;
        for (pos, _) in unicode_linebreak::linebreaks(para) {
            let end = start + para[start..pos].trim_end().len();
            let (glyphs, adv) = rich.shape(fonts, p0 + start, p0 + end).map_err(|e| r.bad("text", e))?;
            let w = adv + tracking * glyphs.last().map_or(0, |g| g.0.track + 1) as f64;
            if w > width
                && let Some(ok) = last_ok
            {
                lines.push((p0 + start, p0 + start + para[start..ok].trim_end().len()));
                start = ok;
                last_ok = Some(pos);
                continue;
            }
            last_ok = Some(pos);
        }
        lines.push((p0 + start, p0 + start + para[start..].trim_end().len()));
    }

    let align = r.text("align").unwrap_or("left");
    let valign = r.text("valign").unwrap_or("top");
    let (ascent, descent) = (rich.ascent, rich.descent);
    let block_h = ascent + descent + line_height * (lines.len().max(1) - 1) as f64;
    let first_baseline = match valign {
        "top" => ascent,
        "baseline" => 0.0,
        "middle" => ascent - block_h / 2.0,
        "bottom" => ascent - block_h,
        o => return Err(r.bad("valign", format!("unknown valign `{o}`"))),
    };

    // Per-glyph reveal: glyph i has weight clamp((reveal - i) / softness).
    let total_glyphs: f64 = 1e9;
    let reveal = r.num("reveal", total_glyphs);
    let softness = r.num("reveal_softness", 1.0).max(1e-3);
    let reveal_offset = r.vecn("reveal_offset", &[0.0, 0.0]);

    let style = stroke_style(&r)?;
    // Output pixels per layout pixel: color glyphs pick their bitmap strike
    // by the size they appear at.
    let screen_scale = seen * (xf.0[0] * xf.0[3] - xf.0[1] * xf.0[2]).abs().sqrt().max(1e-6);
    let mut images: Vec<GlyphImage> = Vec::new();

    // Per-glyph animators: each glyph evaluates the glyph_* params at its
    // own time, t - stagger * (its place in stagger_order).
    let animated = GLYPH_ANIMATORS.iter().any(|p| r.node.params.contains_key(*p));
    let stagger = r.num("stagger", 0.0);
    let order_mode = r.text("stagger_order").unwrap_or("forward");
    let total = if animated {
        let mut n = 0;
        for &(a, b) in &lines {
            let shaped = rich.shape(fonts, a, b).map_err(|e| r.bad("text", e))?.0;
            n += shaped.iter().map(|g| g.0.unit as usize + 1).max().unwrap_or(0);
        }
        n
    } else {
        0
    };
    let order = |g: usize| -> f64 {
        match order_mode {
            "reverse" => (total.saturating_sub(1) - g.min(total.saturating_sub(1))) as f64,
            "center" => (g as f64 - (total as f64 - 1.0) / 2.0).abs(),
            "random" => {
                let mut x = (g as u32 ^ 0x9E37_79B9).wrapping_mul(0x85EB_CA6B);
                x ^= x >> 13;
                x = x.wrapping_mul(0xC2B2_AE35);
                x ^= x >> 16;
                (x as f64 / u32::MAX as f64 * total as f64).floor()
            }
            _ => g as f64,
        }
    };
    let at = |name: &str, tk: f64, default: &[f64]| -> Vec<f64> {
        let mut v = r
            .node
            .params
            .get(name)
            .and_then(|p| p.eval(tk))
            .unwrap_or_else(|| default.to_vec());
        if v.len() == 1 && default.len() > 1 {
            v = vec![v[0]; default.len()];
        }
        v.resize(default.len(), 0.0);
        v
    };

    // Text on a path: each glyph's center rides the path (its baseline on
    // the path for valign baseline), turned to the path's direction.
    let on_path = match r.text("on_path") {
        Some(d) => Some(ArcPath::new(&r.svg("on_path", d)?).map_err(|_| r.endless())?),
        None => None,
    };
    let path_offset = r.num("path_offset", 0.0);

    // Lay out every line first: marks (highlights, underlines) sweep
    // across lines in reading order.
    let mut laid: Vec<(Vec<(LineGlyph, usize)>, f64, f64)> = Vec::with_capacity(lines.len());
    for (li, &(la, lb)) in lines.iter().enumerate() {
        let (glyphs, adv) = rich.shape(fonts, la, lb).map_err(|e| r.bad("text", e))?;
        let width = adv + tracking * glyphs.last().map_or(0, |g| g.0.track) as f64;
        let x0 = match (align, &on_path) {
            ("left", None) => 0.0,
            ("center", None) => -width / 2.0,
            ("right", None) => -width,
            // Along a path, alignment is to the path's start, middle or end.
            ("left", Some(_)) => 0.0,
            ("center", Some(p)) => (p.length - width) / 2.0,
            ("right", Some(p)) => p.length - width,
            (o, _) => return Err(r.bad("align", format!("unknown align `{o}`"))),
        } + if on_path.is_some() { path_offset } else { 0.0 };
        laid.push((glyphs, x0, first_baseline + li as f64 * line_height));
    }

    // Marks: runs of consecutive glyphs whose style highlights or
    // underlines, as (style, x from, x to, baseline).
    let mut marks: Vec<(usize, f64, f64, f64)> = Vec::new();
    if on_path.is_none() {
        for (glyphs, x0, baseline) in &laid {
            let mut prev: Option<usize> = None;
            for (gl, si) in glyphs {
                let st = &rich.styles[*si];
                if st.highlight.is_none() && st.underline <= 0.0 {
                    prev = None;
                    continue;
                }
                let gx = x0 + gl.x + tracking * gl.track as f64;
                match marks.last_mut() {
                    Some(m) if prev == Some(*si) => m.2 = gx + gl.advance,
                    _ => marks.push((*si, gx, gx + gl.advance, *baseline)),
                }
                prev = Some(*si);
            }
        }
    }
    // `draw` is the share of a style's marks drawn, as one stroke.
    let mut length: HashMap<usize, (f64, f64)> = HashMap::new();
    for &(si, xa, xb, _) in &marks {
        length.entry(si).or_default().0 += xb - xa;
    }

    // Highlights go behind the type; glyphs and underlines in front.
    let mut back: Vec<(BezPath, [f32; 4])> = Vec::new();
    let mut front: Vec<(BezPath, f32, Option<[f32; 4]>)> = Vec::new();
    for &(si, xa, xb, baseline) in &marks {
        let st = &rich.styles[si];
        let (total, done) = length[&si];
        let d = ((st.draw * total - done) / (xb - xa).max(1e-9)).clamp(0.0, 1.0);
        length.get_mut(&si).unwrap().1 += xb - xa;
        if d <= 0.0 {
            continue;
        }
        let y = baseline - st.rise;
        // (Its round ends become curves as they are, as many as they are large.)
        if ![xa, xb, y, st.size, st.underline].iter().all(|v| v.abs() <= LARGEST) {
            return Err(r.endless());
        }
        if let Some(c) = st.highlight {
            let pad = st.size * 0.12;
            let (a, b) = (xa - pad, xb + pad);
            let rect =
                kurbo::RoundedRect::new(a, y - st.size * 0.8, a + (b - a) * d, y + st.size * 0.22, st.size * 0.1);
            back.push((to_kurbo(xf) * kurbo::Shape::to_path(&rect, 0.05), c));
        }
        if st.underline > 0.0 {
            let (th, uy) = (st.underline, y + st.size * 0.13);
            let rect = kurbo::RoundedRect::new(xa, uy - th / 2.0, xa + (xb - xa) * d, uy + th / 2.0, th / 2.0);
            front.push((
                to_kurbo(xf) * kurbo::Shape::to_path(&rect, 0.05),
                1.0,
                st.underline_color.or(st.color),
            ));
        }
    }

    // Glyphs reveal and animate by their unit: the glyph itself in Latin text.
    let mut unit_base = 0usize;
    for (glyphs, x0, baseline) in &laid {
        let (x0, baseline) = (*x0, *baseline);
        let units = glyphs.iter().map(|g| g.0.unit as usize + 1).max().unwrap_or(0);
        // The span of a unit of several glyphs: it turns about its middle.
        let mut spans: HashMap<u32, (f64, f64, u32)> = HashMap::new();
        if animated {
            for (gl, _) in glyphs {
                let x = x0 + gl.x + tracking * gl.track as f64;
                let e = spans.entry(gl.unit).or_insert((x, x, 0));
                (e.0, e.1, e.2) = (e.0.min(x), e.1.max(x + gl.advance), e.2 + 1);
            }
        }
        for (gl, si) in glyphs {
            if ultrafast_graph::stopped() {
                return Err(r.endless());
            }
            let st = &rich.styles[*si];
            let gi = unit_base + gl.unit as usize;
            let w = ((reveal - gi as f64) / softness).clamp(0.0, 1.0);
            if w <= 0.0 {
                continue;
            }
            let gv: &[rustybuzz::Variation] = if gl.font == st.font { &st.vars } else { &[] };
            let outline = fonts.glyph(gl.font, gl.id, gv).map_err(|e| r.bad("font", e))?;
            // Color glyphs (emoji) are drawn from their bitmaps (their
            // outlines, if any, are placeholders).
            let bitmap = if fonts.has_color_bitmaps(gl.font) {
                fonts.glyph_bitmap(gl.font, gl.id, st.size * screen_scale)
            } else {
                None
            };
            if bitmap.is_none() && outline.elements().is_empty() {
                continue;
            }
            let scale = gl.scale;
            let ox = x0 + gl.x + tracking * gl.track as f64 + reveal_offset[0] * (1.0 - w);
            let oy = baseline - gl.y - st.rise + reveal_offset[1] * (1.0 - w);
            let (anim, w) = if animated {
                let tk = r.t - stagger * order(gi);
                let off = at("glyph_offset", tk, &[0.0, 0.0]);
                let sc = at("glyph_scale", tk, &[1.0, 1.0]);
                let rot = at("glyph_rotation", tk, &[0.0])[0].to_radians();
                let op = at("glyph_opacity", tk, &[1.0])[0].clamp(0.0, 1.0);
                // About the glyph's own ink center.
                let bb = match &bitmap {
                    Some(b) => {
                        kurbo::Rect::new(b.place[0], b.place[1], b.place[0] + b.place[2], b.place[1] + b.place[3])
                    }
                    None => outline.bounding_box(),
                };
                let (cx, cy) = match spans.get(&gl.unit) {
                    Some(&(a, b, n)) if n > 1 => ((a + b) / 2.0, baseline - st.rise - st.size * 0.35),
                    _ => (ox + (bb.x0 + bb.x1) / 2.0 * scale, oy - (bb.y0 + bb.y1) / 2.0 * scale),
                };
                let a = Affine::translate(cx + off[0], cy + off[1])
                    .mul(Affine::rotate(rot))
                    .mul(Affine::scale(sc[0], sc[1]))
                    .mul(Affine::translate(-cx, -cy));
                (a, w * op)
            } else {
                (Affine::IDENTITY, w)
            };
            if w <= 0.0 {
                continue;
            }
            let xf = match &on_path {
                Some(p) => {
                    let c = x0 + gl.x + tracking * gl.track as f64 + gl.advance / 2.0;
                    let ((px, py), angle) = p.at(c);
                    xf.mul(Affine::translate(px, py))
                        .mul(Affine::rotate(angle))
                        .mul(Affine::translate(-c, 0.0))
                }
                None => xf,
            };
            let xf = xf.mul(anim);
            // Font units are y-up; flip into pixel space (slanted for a
            // synthetic italic).
            let slant = if gl.upright { 0.0 } else { st.slant };
            let local = Affine([scale, 0.0, slant * scale, -scale, 0.0, 0.0]);
            if let Some(b) = bitmap {
                // The bitmap's unit square onto its place in font units.
                let p = b.place;
                let m = xf.mul(Affine::translate(ox, oy)).mul(local).mul(Affine([
                    p[2],
                    0.0,
                    0.0,
                    -p[3],
                    p[0],
                    p[1] + p[3],
                ]));
                images.push(GlyphImage {
                    bitmap: b,
                    xf: m.0,
                    weight: w as f32,
                });
                continue;
            }
            match &style {
                Some(s) => {
                    let unit = outlined(&(to_kurbo(local) * (*outline).clone()), s, TOLERANCE * 0.25)
                        .map_err(|_| r.endless())?;
                    let place = xf.mul(Affine::translate(ox, oy));
                    front.push((to_kurbo(place) * unit, w as f32, st.color));
                }
                None => {
                    let glyph_xf = xf.mul(Affine::translate(ox, oy)).mul(local);
                    front.push((to_kurbo(glyph_xf) * (*outline).clone(), w as f32, st.color));
                }
            }
        }
        unit_base += units;
    }

    // Color groups: every highlight color, then every type color, each
    // composited over the ones before.
    let mut groups: Vec<Option<[f32; 4]>> = Vec::new();
    let group_of = |c: Option<[f32; 4]>, from: usize, groups: &mut Vec<Option<[f32; 4]>>| -> u32 {
        match groups[from..].iter().position(|g| *g == c) {
            Some(i) => (from + i) as u32,
            None if groups.len() < MAX_GROUPS => {
                groups.push(c);
                (groups.len() - 1) as u32
            }
            None => (MAX_GROUPS - 1) as u32,
        }
    };
    let mut out = Vec::with_capacity(back.len() + front.len());
    for (p, c) in back {
        let g = group_of(Some(c), 0, &mut groups);
        out.push((p, 1.0, g));
    }
    let first_front = groups.len();
    for (p, w, c) in front {
        let g = group_of(c, first_front, &mut groups);
        out.push((p, w, g));
    }
    if groups.len() == 1 && groups[0].is_none() {
        groups.clear();
    }
    Ok(((out, groups), images, unit_base))
}

/// Decoding text: characters settle into place in a shuffled order as
/// `scramble` goes 0 to 1; the rest cycle through `scramble_chars`, a new
/// pick every other frame. Spaces and line breaks keep their place.
fn scramble(content: &str, progress: f64, r: &Reader) -> String {
    let chars: Vec<char> = r
        .text("scramble_chars")
        .unwrap_or("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789#%&*+/<>=?")
        .chars()
        .collect();
    if chars.is_empty() || progress >= 1.0 {
        return content.to_string();
    }
    let hash = |a: u64, b: u64| {
        let mut x = a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        x ^= x >> 29;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^ (x >> 32)
    };
    let n = content.chars().filter(|c| !c.is_whitespace()).count().max(1);
    let tick = (r.t * 15.0).floor() as u64;
    let mut k = 0;
    content
        .chars()
        .enumerate()
        .map(|(i, c)| {
            if c.is_whitespace() {
                return c;
            }
            k += 1;
            // Each character settles at its own point of the progress.
            let order = (hash(i as u64, 7) % 10_000) as f64 / 10_000.0 * 0.6 + (k as f64 / n as f64) * 0.4;
            if order < progress {
                c
            } else {
                chars[(hash(i as u64, tick) % chars.len() as u64) as usize]
            }
        })
        .collect()
}

/// With `number` (animatable), the text is that value formatted with
/// `decimals`, `thousands` separator, `prefix` and `suffix`, for counters.
fn number_content(r: &Reader) -> Option<String> {
    let v = r
        .node
        .params
        .get("number")
        .and_then(|p| p.eval(r.t))
        .and_then(|v| v.first().copied())?;
    let decimals = r.num("decimals", 0.0).clamp(0.0, 8.0) as usize;
    let s = format!("{:.*}", decimals, v.abs());
    let (int, frac) = s
        .split_once('.')
        .map(|(a, b)| (a, Some(b)))
        .unwrap_or((s.as_str(), None));
    let sep = r.text("thousands").unwrap_or(",");
    let mut grouped = String::new();
    for (i, c) in int.chars().enumerate() {
        if i > 0 && (int.len() - i) % 3 == 0 {
            grouped.push_str(sep);
        }
        grouped.push(c);
    }
    let sign = if v < 0.0 && s.chars().any(|c| c.is_ascii_digit() && c != '0') {
        "-"
    } else {
        ""
    };
    Some(format!(
        "{}{sign}{grouped}{}{}",
        r.text("prefix").unwrap_or(""),
        frac.map(|f| format!(".{f}")).unwrap_or_default(),
        r.text("suffix").unwrap_or("")
    ))
}

/// OpenType features: the node's own, plus tabular figures for counters so
/// digits do not jitter as they change.
fn text_features(r: &Reader) -> Vec<rustybuzz::Feature> {
    let mut f: Vec<rustybuzz::Feature> = match r.text("features") {
        Some(f) => f.split(',').filter_map(|s| s.trim().parse().ok()).collect(),
        None => Vec::new(),
    };
    if (r.node.params.contains_key("number") || r.node.params.contains_key("scramble"))
        && !r.text("features").is_some_and(|s| s.contains("tnum"))
        && let Ok(t) = "tnum".parse()
    {
        f.push(t);
    }
    f
}

/// A path measured by arc length, for text that follows it.
struct ArcPath {
    pts: Vec<(f64, f64)>,
    cum: Vec<f64>,
    length: f64,
    closed: bool,
}

impl ArcPath {
    fn new(p: &BezPath) -> Result<Self, Endless> {
        fits(p, 0.05, MOST_EDGE)?;
        let mut pts: Vec<(f64, f64)> = Vec::new();
        let mut closed = false;
        // Text follows the first subpath only.
        let mut done = false;
        kurbo::flatten(p.iter(), 0.05, |el| match el {
            _ if done => {}
            kurbo::PathEl::MoveTo(q) => {
                if pts.is_empty() {
                    pts.push((q.x, q.y));
                } else {
                    done = true;
                }
            }
            kurbo::PathEl::LineTo(q) => pts.push((q.x, q.y)),
            kurbo::PathEl::ClosePath => {
                closed = true;
                done = true;
            }
            _ => {}
        });
        if closed && pts.len() > 1 && pts.first() != pts.last() {
            pts.push(pts[0]);
        }
        if pts.len() < 2 {
            pts = vec![(0.0, 0.0), (1.0, 0.0)];
        }
        let mut cum = vec![0.0];
        for w in pts.windows(2) {
            let d = ((w[1].0 - w[0].0).powi(2) + (w[1].1 - w[0].1).powi(2)).sqrt();
            cum.push(cum.last().unwrap() + d);
        }
        let length = cum.last().copied().unwrap_or(0.0).max(1e-9);
        Ok(ArcPath {
            pts,
            cum,
            length,
            closed,
        })
    }

    /// Point and direction (radians) at arc length `s`. Closed paths wrap;
    /// open ones continue straight past their ends.
    fn at(&self, s: f64) -> ((f64, f64), f64) {
        let s = if self.closed { s.rem_euclid(self.length) } else { s };
        let i = match self.cum.binary_search_by(|c| c.total_cmp(&s)) {
            Ok(i) => i.min(self.pts.len() - 2),
            Err(i) => i.saturating_sub(1).min(self.pts.len() - 2),
        };
        let (a, b) = (self.pts[i], self.pts[i + 1]);
        let seg = (self.cum[i + 1] - self.cum[i]).max(1e-9);
        let u = (s - self.cum[i]) / seg;
        let angle = (b.1 - a.1).atan2(b.0 - a.0);
        ((a.0 + (b.0 - a.0) * u, a.1 + (b.1 - a.1) * u), angle)
    }
}

/// One glyph of a measured line, in pixels from the baseline origin (before
/// alignment and placement).
#[derive(Debug, Clone, serde::Serialize)]
pub struct GlyphBox {
    /// The text this glyph sets (a ligature covers several characters).
    pub text: String,
    /// Pen position and advance, tracking included.
    pub x: f64,
    pub advance: f64,
    /// Ink box [x0, y0, x1, y1] (y down; None for spaces).
    pub ink: Option<[f64; 4]>,
}

/// Line metrics of a single-line `text` node: glyph boxes, total advance,
/// ascent and descent (pixels). For agents laying out type by hand, such as
/// one 3D mesh per letter.
#[derive(Debug, Clone, serde::Serialize)]
pub struct LineMetrics {
    pub glyphs: Vec<GlyphBox>,
    pub advance: f64,
    pub ascent: f64,
    pub descent: f64,
}

pub fn measure(id: &str, node: &Node, t: f64, fonts: &mut Fonts, base: &Path) -> Result<LineMetrics, GeomError> {
    let r = Reader { id, node, t };
    let rich = rich(&r, &r, fonts, base)?;
    let content = rich.plain.as_str();
    let tracking = r.num("tracking", 0.0);
    let (laid, adv) = rich.shape(fonts, 0, content.len()).map_err(|e| r.bad("text", e))?;
    let mut glyphs = Vec::new();
    for (gl, si) in laid.iter() {
        let st = &rich.styles[*si];
        let start = gl.cluster;
        let end = laid
            .iter()
            .map(|g| g.0.cluster)
            .filter(|&c| c > start)
            .min()
            .unwrap_or(content.len());
        let x = gl.x + tracking * gl.track as f64;
        let gv: &[rustybuzz::Variation] = if gl.font == st.font { &st.vars } else { &[] };
        let outline = fonts.glyph(gl.font, gl.id, gv).map_err(|e| r.bad("font", e))?;
        let ink = (!outline.elements().is_empty()).then(|| {
            let b = outline.bounding_box();
            let s = gl.scale;
            let y = gl.y + st.rise;
            [x + b.x0 * s, -b.y1 * s - y, x + b.x1 * s, -b.y0 * s - y]
        });
        glyphs.push(GlyphBox {
            text: content.get(start..end).unwrap_or("").to_string(),
            x,
            advance: gl.advance + tracking,
            ink,
        });
    }
    Ok(LineMetrics {
        advance: adv + tracking * laid.last().map_or(0, |g| g.0.track) as f64,
        ascent: rich.ascent,
        descent: rich.descent,
        glyphs,
    })
}

/// Builds the geometry of a `text` node under `outer`.
pub fn text_node(
    id: &str,
    node: &Node,
    fmt: &Format,
    t: f64,
    outer: Affine,
    fonts: &mut Fonts,
    base: &Path,
) -> Result<Geometry, GeomError> {
    let mut g = Geometry::empty();
    let xf = text_place(id, node, t, outer);
    let ((paths, groups), images, units) = layout_text(id, node, fmt, t, xf, 1.0, fonts, base)?;
    for (path, w, group) in paths {
        if ultrafast_graph::stopped() {
            return Err(GeomError::Endless(id.to_string()));
        }
        flatten_closed(&path, w, group, &mut g).map_err(|_| GeomError::Endless(id.to_string()))?;
    }
    g.groups = groups;
    g.units = units;
    for im in images {
        g.push_image(im);
    }
    Ok(g)
}

/// The outline of a `path` or `text` node at no place of its own: its
/// `position` and what it is under are put on by [`Cut::placed`]. `strike`
/// is the size color glyphs are picked for ([`strike_size`]). Depends on
/// nothing but the node's [`content_key`] and, where it has color glyphs, the
/// strike.
pub fn outline_at_rest(
    id: &str,
    node: &Node,
    fmt: &Format,
    t: f64,
    strike: f64,
    fonts: &mut Fonts,
    base: &Path,
) -> Result<Outline, GeomError> {
    match node.op.as_str() {
        "text" => {
            let xf = turn(&Reader { id, node, t }, [0.0, 0.0]);
            let ((paths, groups), images, units) = layout_text(id, node, fmt, t, xf, strike, fonts, base)?;
            Ok(Outline {
                groups,
                images,
                units,
                ..Outline::new(paths)
            })
        }
        _ => {
            // (A shape's placement is in its outline.)
            let xf = match node.params.contains_key(SHAPE) {
                true => Affine::IDENTITY,
                false => turn(&Reader { id, node, t }, [0.0, 0.0]),
            };
            Ok(Outline::new(vec![(path_outline(id, node, fmt, t, xf)?, 1.0, 0)]))
        }
    }
}

/// Params of a `text` that move, size or color it as one: whatever else changes
/// as it plays changes its glyphs.
const TEXT_AS_ONE: &[&str] = &["position", "anchor", "scale", "rotation", "color", "opacity"];

/// The filled outlines of a `text` in its own space, one per color, each over
/// the ones before (no color: its own); [`Placement::of_path`] puts them in
/// place. None when they are not all there is to it: its glyphs change as it
/// plays or are pictures, some show only in part, or their strokes depend on
/// its size. (Nor for one that can't be laid out: drawing it says why.)
pub fn text_at_rest(
    id: &str,
    node: &Node,
    fmt: &Format,
    fonts: &mut Fonts,
    base: &Path,
) -> Option<Vec<(BezPath, Option<[f32; 4]>)>> {
    let changes = |(k, p): (&String, &Param)| p.is_animated() && !TEXT_AS_ONE.contains(&k.as_str());
    if node.params.iter().any(changes) || ["scramble", "stroke"].iter().any(|k| node.params.contains_key(*k)) {
        return None;
    }
    let ((paths, groups), images, _) = layout_text(id, node, fmt, 0.0, Affine::IDENTITY, 1.0, fonts, base).ok()?;
    if !images.is_empty() || paths.iter().any(|p| p.1 != 1.0) {
        return None;
    }
    let mut out: Vec<(BezPath, Option<[f32; 4]>)> = match groups.is_empty() {
        true => vec![(BezPath::new(), None)],
        false => groups.into_iter().map(|c| (BezPath::new(), c)).collect(),
    };
    for (path, _, group) in &paths {
        out.get_mut(*group as usize)?.0.extend(path.elements().iter().copied());
    }
    out.retain(|(path, _)| !path.elements().is_empty());
    Some(out)
}

/// Where a node's outline from [`outline_at_rest`] goes under `outer`.
pub fn outline_place(node: &Node, t: f64, outer: Affine) -> Affine {
    let at = match node.params.contains_key(SHAPE) {
        true => [0.0, 0.0],
        false => {
            let p = Reader { id: "", node, t }.vecn("position", &[0.0, 0.0]);
            [p[0], p[1]]
        }
    };
    outer.mul(Affine::translate(at[0], at[1]))
}

/// The node's own placement affine at `t` (position, anchor, scale,
/// rotation), as text and path geometry apply it.
pub fn placement_affine(node: &Node, t: f64) -> Affine {
    Placement::of_path(node).map_or(Affine::IDENTITY, |p| p.at(t))
}

/// Params that place a path: they move its outline, not change it.
const PLACED_BY: &[&str] = &["position", "anchor", "scale", "rotation"];

/// Whether a path's own placement changes over time.
pub fn placement_changes(node: &Node) -> bool {
    !node.params.contains_key(SHAPE)
        && PLACED_BY
            .iter()
            .any(|k| node.params.get(*k).is_some_and(Param::is_animated))
}

/// Whether a path's param says how it is painted and lit, and nothing of its
/// outline.
pub fn paints(param: &str) -> bool {
    PAINTS.contains(&param) || param.starts_with("texture")
}

const PAINTS: &[&str] = &[
    "color",
    "opacity",
    "fill_rule",
    "stroke_color",
    "toon",
    "tones",
    "tones_in",
    "warm_shade",
    "lit_width",
    "shade_width",
    "limb",
];

/// The params of a path that change its outline over time.
fn outlined_by(node: &Node) -> impl Iterator<Item = (&String, &Param)> {
    // (A `shape` drawn as a path is placed by its outline.)
    let shape = node.params.contains_key(SHAPE);
    node.params
        .iter()
        .filter(move |(k, p)| p.is_animated() && !paints(k) && (shape || !PLACED_BY.contains(&k.as_str())))
}

/// Whether the line of a path is always the same, whatever its stroke does along
/// it.
fn is_steady(node: &Node) -> bool {
    // (The stroke of a `shape` drawn as a path is inside its outline.)
    let strokes = |k: &str| !node.params.contains_key(SHAPE) && STROKE_PARAMS.contains(&k);
    !boils(node) && outlined_by(node).all(|(k, _)| strokes(k))
}

/// Whether a path's outline changes over time, where it is placed aside.
pub fn outline_changes(node: &Node) -> bool {
    boils(node) || outlined_by(node).next().is_some()
}

/// Whether a path's edge is drawn again and again.
fn boils(node: &Node) -> bool {
    let often = |p: &Param| p.is_animated() || p.eval(0.0).is_some_and(|v| v.first().is_some_and(|b| *b > 0.0));
    node.params.contains_key(ROUGH) && node.params.get("boil").is_some_and(often)
}

/// How far (px, in its own space) the points of a path's outline go between
/// three instants (its own times), and how far at the second they are from
/// halfway between the others; none when that can't be told, as it is made of
/// other curves at each.
pub fn outline_goes(id: &str, node: &Node, fmt: &Format, t: [f64; 3]) -> Option<[f64; 2]> {
    // (Dashes go along a line as its length changes.)
    if node.params.contains_key("dash") {
        return None;
    }
    let half = t.map(|t| Reader { id, node, t }.num("stroke", 0.0).max(0.0) / 2.0);
    // (With no width at all, it is filled.)
    if half.iter().any(|w| (*w > 0.0) != (half[0] > 0.0)) {
        return None;
    }
    let [a, b, c] = t.map(|t| local_path(id, node, fmt, t).ok());
    let (a, b, c) = (a?, b?, c?);
    if a.elements().len() != b.elements().len() || b.elements().len() != c.elements().len() {
        return None;
    }
    let mut most = [
        (half[2] - half[0])
            .abs()
            .max((half[1] - half[0]).abs())
            .max((half[2] - half[1]).abs()),
        (half[0] + half[2] - 2.0 * half[1]).abs() / 2.0,
    ];
    let [far, off] = most;
    let mut point = |a: Point, b: Point, c: Point| {
        let go = (c - a).hypot().max((b - a).hypot()).max((c - b).hypot());
        most[0] = most[0].max(far + go);
        most[1] = most[1].max(off + ((a.to_vec2() + c.to_vec2()) / 2.0 - b.to_vec2()).hypot());
    };
    for ((a, b), c) in a.iter().zip(b.iter()).zip(c.iter()) {
        match (a, b, c) {
            (PathEl::MoveTo(a), PathEl::MoveTo(b), PathEl::MoveTo(c))
            | (PathEl::LineTo(a), PathEl::LineTo(b), PathEl::LineTo(c)) => point(a, b, c),
            (PathEl::QuadTo(a, p), PathEl::QuadTo(b, q), PathEl::QuadTo(c, r)) => {
                point(a, b, c);
                point(p, q, r);
            }
            (PathEl::CurveTo(a, d, p), PathEl::CurveTo(b, e, q), PathEl::CurveTo(c, f, r)) => {
                point(a, b, c);
                point(d, e, f);
                point(p, q, r);
            }
            (PathEl::ClosePath, PathEl::ClosePath, PathEl::ClosePath) => {}
            _ => return None,
        }
    }
    most.iter().all(|v| v.is_finite()).then_some(most)
}

/// Which of its outlines a path has at `t` (its own time); see
/// [`outline_changes`].
pub fn outline_key(node: &Node, t: f64) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    for (k, p) in outlined_by(node) {
        k.hash(&mut h);
        for v in p.eval(t).unwrap_or_default() {
            v.to_bits().hash(&mut h);
        }
    }
    redrawn(node, t).hash(&mut h);
    h.finish() | 1
}

/// Hash of what a geometry's shape depends on apart from where it is
/// placed: everything but `position` and the outer transform. Two
/// geometries with equal content keys and the same linear transform differ
/// only by a translation.
pub fn content_key(node: &Node, t: f64) -> u64 {
    keyed(node, t, &Affine::IDENTITY, Some("position"))
}

/// Stable hash of everything a geometry depends on, for caching.
pub fn geometry_key(node: &Node, t: f64, outer: &Affine) -> u64 {
    keyed(node, t, outer, None)
}

/// [`geometry_key`], apart from the param `without`.
fn keyed(node: &Node, t: f64, outer: &Affine, without: Option<&str>) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    node.op.hash(&mut h);
    for (k, p) in node.params.iter().filter(|(k, _)| Some(k.as_str()) != without) {
        k.hash(&mut h);
        match p {
            Param::Text(s) => s.hash(&mut h),
            p => {
                for v in p.eval(t).unwrap_or_default() {
                    v.to_bits().hash(&mut h);
                }
            }
        }
    }
    for v in outer.0 {
        v.to_bits().hash(&mut h);
    }
    // A rough edge that is drawn again and again.
    redrawn(node, t).hash(&mut h);
    // Scrambling text changes characters on its own clock until it is done.
    if node
        .params
        .get("scramble")
        .and_then(|p| p.eval(t))
        .is_some_and(|v| v.first().is_some_and(|&p| p < 1.0))
    {
        ((t * 15.0).floor() as i64).hash(&mut h);
    }
    // Staggered glyph animators read their params at shifted times, so the
    // geometry can change while the values at `t` hold still.
    let staggered = node
        .params
        .get("stagger")
        .and_then(|p| p.eval(t))
        .is_some_and(|v| v.first() != Some(&0.0));
    if staggered
        && GLYPH_ANIMATORS
            .iter()
            .any(|p| node.params.get(*p).is_some_and(Param::is_animated))
    {
        t.to_bits().hash(&mut h);
    }
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(json: &str) -> Node {
        serde_json::from_str(json).unwrap()
    }

    /// Cloth hangs the same whether what is known of it is kept or not, and is worked
    /// out again only where more of it changes than the way the legs go.
    #[test]
    fn kept_cloth_hangs_as_it_would_anew() {
        let fmt = picture();
        // The hips, a thigh, both ways of its front and back, how much it is sat on,
        // half the hips, a leg's thickness, the ground, how much it goes so, falls, and
        // reaches under.
        let legs = |a: f64, sits: f64, falls: f64, under: f64| {
            let [back, x, y] = [-a * 0.7, a.sin() * 0.1, a.cos()];
            format!(
                "[1,2,70,{a},{},{back},{},{sits},24,14,{x},{y},150,1,{falls},{under}]",
                a / 3.0,
                back - 0.4
            )
        };
        // Seen from the front, over a lap: the knees go apart.
        let lap = |x: f64| format!("[0,0,-60,12,14,{},40,{},42,5,1,120,118,1,16,0]", -14.0 - x, 14.0 + x);
        let keys = |v: [String; 4]| {
            let one = |(k, v): (usize, &String)| format!(r#"{{"t":{k},"v":{v}}}"#);
            let all: Vec<String> = v.iter().enumerate().map(one).collect();
            format!(r#""drape":{{"keys":[{}]}}"#, all.join(","))
        };
        let walks = [0.0, 0.5, -0.4, 0.9];
        let skirt = r#""d":"M-20 -10L20 -10Q30 40 34 130L-34 130Q-30 40 -20 -10ZM0 -40L4 -30L-4 -30Z""#;
        let films = [
            ("walks", skirt, walks.map(|a| legs(a, 0.0, 0.5, 14.0)), "", 1),
            (
                "lies on the ground",
                skirt,
                walks.map(|a| legs(a, 0.0, 0.0, -5.0)),
                "",
                1,
            ),
            (
                "in the light",
                skirt,
                walks.map(|a| legs(a, 0.2, 0.0, 20.0)),
                r#","drape_unseen":true"#,
                1,
            ),
            ("on a lap", skirt, [0.0, 9.0, 4.0, 20.0].map(lap), "", 1),
            // (It sits down, then stays so.)
            (
                "sits down",
                skirt,
                [(0.0, 0.0), (0.8, 0.5), (1.5, 1.0), (1.4, 1.0)].map(|(a, sits)| legs(a, sits, 0.7, 20.0)),
                "",
                13,
            ),
            (
                "a stroke",
                skirt,
                walks.map(|a| legs(a, 0.0, 0.5, 14.0)),
                r#","stroke":[1,0,0,1],"stroke_width":3"#,
                1,
            ),
        ];
        for (name, d, hangs, more, made) in films {
            let n = node(&format!(r#"{{"op":"path","params":{{{d},{}{more}}}}}"#, keys(hangs)));
            let kept = Hanging::of(&n).expect(name);
            let (mut cloths, mut last) = (0, None::<Arc<Cloth>>);
            let mut ways = std::collections::HashSet::new();
            for k in 0..=17 {
                let t = 2.9 * k as f64 / 17.0;
                let of = |kept: Option<&Hanging>| filled_outline(name, &n, &fmt, t, 2.0, kept).unwrap();
                let (known, anew) = (of(Some(&kept)), of(None));
                assert_eq!(known.elements(), anew.elements(), "{name} at {t}");
                ways.insert(format!("{anew:?}"));
                let now = kept.cloth.lock().unwrap().clone();
                cloths += i32::from(!last.iter().zip(&now).any(|(a, b)| Arc::ptr_eq(a, b)));
                last = now;
            }
            assert!(ways.len() > 16, "{name}: {}", ways.len());
            assert_eq!(cloths, made, "{name}");
        }
        // Where the outline itself changes, or none of it does, nothing is kept.
        let still = legs(0.3, 0.0, 0.5, 14.0);
        for other in [
            format!(r#"{skirt},"drape":{still}"#),
            format!(
                r#"{skirt},"to":"M0 0L9 9","morph":{{"expr":"t"}},{}"#,
                keys(walks.map(|a| legs(a, 0.0, 0.5, 14.0)))
            ),
            format!(r#""kind":"star",{}"#, keys(walks.map(|a| legs(a, 0.0, 0.5, 14.0)))),
        ] {
            let n = node(&format!(r#"{{"op":"path","params":{{{other}}}}}"#));
            assert!(Hanging::of(&n).is_none(), "{other}");
        }
    }

    /// The other states of an outline add up: a mouth opens while it smiles,
    /// and each moves the points it moves, whatever the others do.
    #[test]
    fn states_of_an_outline_add_up() {
        let fmt = picture();
        let at = |json: &str, t: f64| local_path("lips", &node(json), &fmt, t);
        let lips = r#""d": "M0 0C1 0 2 0 3 0L3 3Z", "mix": "M0 0C1 0 2 0 3 0L3 9Z | M-2 -4C1 0 2 0 3 0L3 3Z""#;
        let point = |p: &BezPath, i: usize| match p.elements()[i] {
            PathEl::MoveTo(p) | PathEl::LineTo(p) | PathEl::CurveTo(_, _, p) => (p.x, p.y),
            _ => panic!(),
        };
        // Both at once, then only the second, then none: `d` as it is.
        let p = at(
            &format!(r#"{{"op": "path", "params": {{{lips}, "mix_by": [0.5, 1]}}}}"#),
            0.0,
        )
        .unwrap();
        assert_eq!(
            (point(&p, 0), point(&p, 1), point(&p, 2)),
            ((-2.0, -4.0), (3.0, 0.0), (3.0, 6.0))
        );
        let p = at(
            &format!(r#"{{"op": "path", "params": {{{lips}, "mix_by": {{"expr": ["0", "t / 4"]}}}}}}"#),
            1.0,
        )
        .unwrap();
        assert_eq!((point(&p, 0), point(&p, 2)), ((-0.5, -1.0), (3.0, 3.0)));
        let p = at(&format!(r#"{{"op": "path", "params": {{{lips}}}}}"#), 0.0).unwrap();
        assert_eq!(
            p.elements(),
            at(r#"{"op": "path", "params": {"d": "M0 0C1 0 2 0 3 0L3 3Z"}}"#, 0.0)
                .unwrap()
                .elements()
        );
        // On top of a morph, too.
        let p = at(
            &format!(
                r#"{{"op": "path", "params": {{{lips}, "mix_by": [1, 0], "to": "M9 9C1 0 2 0 3 0L3 3Z", "morph": 1}}}}"#
            ),
            0.0,
        )
        .unwrap();
        assert_eq!((point(&p, 0), point(&p, 2)), ((9.0, 9.0), (3.0, 9.0)));
        // A state that is built otherwise is refused, and which one is said.
        let wrong = |more: &str| {
            let e = at(
                &format!(r#"{{"op": "path", "params": {{"d": "M0 0L3 3Z", "mix_by": [1, 1], {more}}}}}"#),
                0.0,
            );
            e.unwrap_err().to_string()
        };
        let e = wrong(r#""mix": "M0 0L4 4Z|M0 0L3 3L4 4Z""#);
        assert!(e.contains("shape 2 isn't built like `d`"), "{e}");
        let e = wrong(r#""mix": "M0 0L4 4Z|M0 0L5 4Z", "to": "M0 0H4V9Z", "morph": 0.5"#);
        assert!(e.contains("`to` has to be, too"), "{e}");
        let arcs = r#""mix": "M0 0A3 3 0 0 1 5.9 0Z|M0 0A3 3 0 1 1 5 0Z", "d": "M0 0A3 3 0 0 1 5.9 0Z""#;
        let e = wrong(arcs);
        assert!(e.contains("shape 2") && e.contains("its arcs as curves"), "{e}");
    }

    /// The pieces of an outline that morphs go where they are written to go,
    /// not to one of like size far off.
    #[test]
    fn a_morph_keeps_its_pieces_apart() {
        let fmt = picture();
        // How far each piece is from left to right, halfway.
        let halfway = |d: &str, to: &str| {
            let dots = format!(r#"{{"op": "path", "params": {{"d": "{d}", "to": "{to}", "morph": 0.5}}}}"#);
            let shape = local_path("dots", &node(&dots), &fmt, 0.0).unwrap();
            let mut at: Vec<(f64, f64)> = polylines(&shape)
                .iter()
                .map(|c| {
                    let x = c.iter().map(|p| p.x);
                    (x.clone().fold(f64::MAX, f64::min), x.fold(f64::MIN, f64::max))
                })
                .collect();
            at.sort_by(|a, b| a.0.total_cmp(&b.0));
            at
        };
        let near = |got: Vec<(f64, f64)>, wants: &[(f64, f64)]| {
            assert_eq!(got.len(), wants.len());
            for (g, w) in got.iter().zip(wants) {
                assert!(
                    (g.0 - w.0).abs() < 1.5 && (g.1 - w.1).abs() < 1.5,
                    "{got:?} for {wants:?}"
                );
            }
        };
        // Two fists, the right one first, their ends rounded so that one arc is
        // a little over half a turn: as many commands, not as many curves.
        let dot = |x: f64, y: f64, w: f64, h: f64, r: f64| {
            format!("M{x} {y}A{w} {h} 0 1 0 {} {y}A{w} {h} 0 1 0 {x} {y}Z", x + r)
        };
        let small = dot(1042.1, 1659.9, 2.0, 3.4, 4.0) + &dot(44.6, 1677.0, 2.0, 3.4, 4.1);
        let large = dot(1025.1, 1447.9, 10.1, 16.8, 20.1) + &dot(43.7, 1465.2, 10.1, 16.8, 20.2);
        let shape = |d: &str| read_path(d).unwrap();
        assert!(!alike(&shape(&small), &shape(&large)));
        near(halfway(&small, &large), &[(44.1, 56.3), (1033.6, 1045.6)]);
        // Written to cross, they cross.
        let crossed = dot(43.7, 1465.2, 10.1, 16.8, 20.2) + &dot(1025.1, 1447.9, 10.1, 16.8, 20.1);
        near(halfway(&small, &crossed), &[(534.4, 546.6), (542.9, 555.0)]);
        // Written with other commands, whichever moves them less: in the order
        // they come in, though the other one is the larger there ...
        let two = "M0 0H40V40H0ZM100 0H130V30H100Z";
        near(
            halfway(two, "M0 0H30V15V30H0ZM100 0H140V40H100Z"),
            &[(0.0, 35.0), (100.0, 135.0)],
        );
        // ... or the largest to the largest.
        near(
            halfway(two, "M100 0H130V15V30H100ZM0 0H40V40H0Z"),
            &[(0.0, 40.0), (100.0, 130.0)],
        );
        // One without a partner grows from a point.
        near(halfway(two, "M0 0H40V40H0Z"), &[(0.0, 40.0), (107.5, 122.5)]);
    }

    /// Which points become which is found once for two outlines: halfway through a
    /// morph they are where they would be if it had begun there, and another
    /// outline's points are its own.
    #[test]
    fn a_morph_goes_on_as_it_began() {
        let round = |r: f64| read_path(&format!("M{r} 0A{r} {r} 0 1 0 {} 0A{r} {r} 0 1 0 {r} 0Z", -r)).unwrap();
        let shape = |last: f64| read_path(&format!("M0 0H40V40L-3 {last}Z")).unwrap();
        // (Neither was seen before: found now, and then remembered.)
        let first = morph(&round(20.0), &shape(17.0), 0.25, false);
        let going: Vec<BezPath> = [0.25, 0.5, 0.75]
            .map(|m| morph(&round(20.0), &shape(17.0), m, false))
            .into();
        assert_eq!(first, going[0]);
        let points = |p: &BezPath| -> Vec<Point> {
            let on = |e: &PathEl| match e {
                PathEl::MoveTo(p) | PathEl::LineTo(p) => Some(*p),
                _ => None,
            };
            p.elements().iter().filter_map(on).collect()
        };
        let [a, b, c] = [0, 1, 2].map(|k| points(&going[k]));
        assert!(a.len() > 8 && a.len() == b.len() && b.len() == c.len());
        for ((a, b), c) in a.iter().zip(&b).zip(&c) {
            assert!(a.midpoint(*c).distance(*b) < 1e-9);
        }
        let other = morph(&round(20.0), &shape(17.5), 0.25, false);
        assert_ne!(first, other);
        assert_ne!(first, morph(&shape(17.0), &round(20.0), 0.25, false));
        // (Too much to be kept is worked out again.)
        let made = Made::<u8>::default();
        made.keep(1, 7, Made::<u8>::POINTS);
        assert_eq!(made.get(1), None);
        for k in 0..5 {
            made.keep(k, k as u8, Made::<u8>::POINTS / 4);
        }
        assert_eq!([0, 3, 4].map(|k| made.get(k)), [None, None, Some(4)]);
    }

    /// Path data that was looked at once is answered for again from memory, and
    /// only for that data: the same data with one number made too large is
    /// refused, however often the first was read.
    #[test]
    fn path_data_read_again_is_answered_alike() {
        let long = |last: &str| {
            let mut d = String::from("M0 0");
            for i in 0..200 {
                d.push_str(&format!(" L{i} {}", i % 7));
            }
            d + " L" + last + " 0Z"
        };
        let (fine, large) = (long("999999999"), long("1000000001"));
        assert!(fine.len() >= 256 && fine.len() == large.len() - 1);
        let once = BezPath::from_svg(&fine).unwrap();
        for _ in 0..3 {
            assert_eq!(read_path(&fine).ok().as_ref(), Some(&once));
            assert!(matches!(read_path(&large), Err(PathTrouble::Endless)));
        }
        // the same text in another place
        let elsewhere = fine.clone();
        assert!(read_path(&elsewhere).is_ok());
        // short data is looked at each time
        assert!(matches!(read_path("M0 0L1e10 0"), Err(PathTrouble::Endless)));
        assert!(read_path("M0 0L1e9 0").is_ok());
    }

    /// [`Cut::placed`] as it was: each line put in place and pushed on its own.
    fn placed_one_by_one(cut: &Cut, m: &Affine) -> Geometry {
        let mut g = Geometry::empty();
        let [a, b, c, d, e, f] = m.0;
        let at = |p: &[f64; 2]| Point::new(a * p[0] + c * p[1] + e, b * p[0] + d * p[1] + f);
        let mut rest = &cut.lines.points[..];
        for &(n, weight, group) in &cut.lines.runs {
            let (run, after) = rest.split_at(n as usize);
            rest = after;
            let mut last = at(&run[0]);
            for p in &run[1..] {
                let next = at(p);
                g.push(last, next, weight, group);
                last = next;
            }
        }
        g
    }

    /// Numbers that look random, the same each time.
    struct Dice(u64);

    impl Dice {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        fn point(&mut self) -> Point {
            Point::new((self.next() - 0.5) * 200.0, (self.next() - 0.5) * 200.0)
        }
    }

    #[test]
    fn lines_put_in_place_at_once_are_those_put_one_by_one() {
        let mut dice = Dice(0x2545_f491_4f6c_dd1d);
        for case in 0..300 {
            // Paths of lines and curves, with points said twice, several
            // subpaths, and some without any curve.
            let mut paths = Vec::new();
            for k in 0..1 + case % 3 {
                let mut p = BezPath::new();
                p.move_to(dice.point());
                for _ in 0..1 + (case * 7) % 40 {
                    match (case % 4 == 0, (dice.next() * 4.0) as u32) {
                        (true, _) | (_, 0) => p.line_to(dice.point()),
                        (_, 1) => p.quad_to(dice.point(), dice.point()),
                        (_, 2) => p.curve_to(dice.point(), dice.point(), dice.point()),
                        _ => {
                            let at = p.elements().last().and_then(|e| e.end_point()).unwrap_or_default();
                            p.line_to(at);
                        }
                    }
                    if dice.next() < 0.1 {
                        p.close_path();
                        p.move_to(dice.point());
                    }
                }
                paths.push((p, 0.5 + k as f32, k as u32));
            }
            let outline = Arc::new(Outline::new(paths));
            let r = dice.next() * std::f64::consts::TAU;
            let z = [1e-3, 0.37, 1.0, 9.5, 400.0][case % 5];
            let m = match case % 11 {
                // Nothing but one place, and everything on one line.
                0 => Affine([0.0, 0.0, 0.0, 0.0, 3.0, 4.0]),
                1 => Affine([z, 0.0, z * 0.5, 0.0, -7.0, 0.25]),
                _ => Affine([
                    z * r.cos(),
                    z * r.sin(),
                    -z * r.sin(),
                    z * r.cos(),
                    dice.next() * 1e3,
                    -dice.next() * 1e3,
                ]),
            };
            let cut = outline.cut(z * (0.5 + dice.next()), usize::MAX);
            let (at_once, one) = (cut.placed(&m), placed_one_by_one(&cut, &m));
            assert!(
                at_once.segments.len() == one.segments.len()
                    && at_once
                        .segments
                        .iter()
                        .zip(&one.segments)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                "case {case}: the lines differ"
            );
            assert_eq!(at_once.bounds, one.bounds, "case {case}");
            assert_eq!(at_once.blocks.len(), at_once.count().div_ceil(BLOCK), "case {case}");
            for (b, lines) in at_once.blocks.iter().zip(at_once.segments.chunks(BLOCK * 8)) {
                let mut own = EMPTY_BOUNDS;
                for s in lines.chunks_exact(8) {
                    grow_by(&mut own, [s[0], s[1]], [s[2], s[3]]);
                }
                assert_eq!(*b, own, "case {case}");
            }
        }
    }

    #[test]
    fn the_largest_number_of_a_path() {
        let p = |d: &str| BezPath::from_svg(d).unwrap();
        assert_eq!(reach(&p("M1 -2 L 3 4 Q -5 6 7 -8 C 9 10 -11 12 0.5 0.25 Z")), 12.0);
        assert_eq!(reach(&BezPath::new()), 0.0);
        assert_eq!(reach(&p("M-0 -0 L 0 0")), 0.0);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for at in 0..6 {
                let mut q = [Point::new(1.0, 2.0); 3];
                let mut v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
                v[at] = bad;
                for (k, pt) in q.iter_mut().enumerate() {
                    *pt = Point::new(v[2 * k], v[2 * k + 1]);
                }
                let mut path = BezPath::new();
                path.move_to((0.5, 0.5));
                path.curve_to(q[0], q[1], q[2]);
                assert_eq!(reach(&path), f64::INFINITY, "{bad} at {at}");
            }
        }
    }

    #[test]
    fn square_flattens_to_four_segments() {
        let n = node(r#"{"op":"path","params":{"d":"M10 10 H 20 V 20 H 10 Z"}}"#);
        let fmt = Format {
            width: 64,
            height: 64,
            fps: 30.0,
            duration: 1.0,
            motion_blur: None,
        };
        let g = path("p", &n, &fmt, 0.0, Affine::IDENTITY).unwrap();
        assert_eq!(g.count(), 4);
        assert_eq!(g.bounds, [10.0, 10.0, 20.0, 20.0]);
    }

    /// The points a curve is cut into at `size`, and where on it they are.
    fn points_of(p: &[Point], size: f64) -> Vec<(f64, Point)> {
        let mut out = vec![(0.0, p[0])];
        let (whole, quad) = match *p {
            [a, b, c] => ([a, b, b, c], true),
            [a, b, c, d] => ([a, b, c, d], false),
            _ => unreachable!(),
        };
        cut_curve(whole, quad, size, None, &mut |part, _, b| out.push((part[1], b)));
        out
    }

    /// Where those lines are at `t` (0 to 1).
    fn walked(v: &[(f64, Point)], t: f64) -> Point {
        let i = v.partition_point(|q| q.0 <= t).clamp(1, v.len() - 1);
        let (a, b) = (v[i - 1], v[i]);
        a.1.lerp(b.1, (t - a.0) / (b.0 - a.0))
    }

    /// The point of a curve at `t`.
    fn on(p: &[Point], t: f64) -> Point {
        let mut q = p.to_vec();
        while q.len() > 1 {
            q = q.windows(2).map(|w| w[0].lerp(w[1], t)).collect();
        }
        q[0]
    }

    /// Curves of all sizes and bends (from a fixed seed), each with sizes it
    /// is seen at.
    fn curves() -> Vec<(Vec<Point>, f64)> {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut out = Vec::new();
        for _ in 0..300 {
            let reach = 10f64.powf(0.3 + 2.2 * next());
            let n = 3 + (next() * 2.0) as usize;
            let p: Vec<Point> = (0..n)
                .map(|_| Point::new(reach * (2.0 * next() - 1.0), reach * (2.0 * next() - 1.0)))
                .collect();
            out.push((p, 2f64.powf(-3.0 + 9.0 * next())));
        }
        out
    }

    /// Lines stay within a little more than the tolerance of the curve.
    #[test]
    fn a_curve_is_cut_fine_enough_for_its_size() {
        for (p, size) in curves() {
            let v = points_of(&p, size);
            for i in 0..=200 {
                let t = i as f64 / 200.0;
                let off = (walked(&v, t) - on(&p, t)).hypot() * size;
                assert!(off <= 1.4 * CUT, "{off} px at {t} of {p:?} at size {size}");
            }
        }
    }

    /// Nor is it cut too coarsely where a film zooms in as far as it can.
    #[test]
    fn a_curve_is_cut_fine_enough_at_any_zoom() {
        let quarter = [(0.0, 1.0), (0.5523, 1.0), (1.0, 0.5523), (1.0, 0.0)].map(|(x, y)| Point::new(x, y));
        for size in [1e6, 3e7, 1e9] {
            let v = points_of(&quarter, size);
            // (A curve bent by a pixel over so many is lines of their root.)
            assert!(
                (v.len() as f64) < 8.0 * size.sqrt(),
                "{} points at size {size}",
                v.len()
            );
            for i in 0..=1000 {
                let t = i as f64 / 1000.0;
                let off = (walked(&v, t) - on(&quarter, t)).hypot() * size;
                assert!(off <= 1.4 * CUT, "{off} px at {t}, size {size}");
            }
        }
        // Numbers that no film has end, too.
        for far in [1e30, 1e200, f64::INFINITY, f64::NAN] {
            let p = quarter.map(|p| Point::new(p.x * far, p.y * far));
            assert!(points_of(&p, 1.0).len() <= (1 << MOST_HALVINGS) + 1);
        }
    }

    /// Where a curve is cut into more lines, or fewer, nothing moves: not at
    /// the sizes that round to the same step either.
    #[test]
    fn a_curve_changes_smoothly_with_its_size() {
        let same = |p: &[Point], a: f64, b: f64, most: f64| {
            let (v, w) = (points_of(p, a), points_of(p, b));
            for i in 0..=64 {
                let t = i as f64 / 64.0;
                let moved = (walked(&v, t) - walked(&w, t)).hypot() * b;
                assert!(moved <= most, "{moved} px at {t} of {p:?} from size {a} to {b}");
            }
        };
        for (p, size) in curves() {
            // A millionth of a size, at sizes through all the changes.
            for k in 0..40 {
                let s = size * 2f64.powf(k as f64 * 0.23);
                same(&p, s, s * (1.0 + 1e-6), 1e-4);
            }
            // One step of sizes to the next: a hundredth of a pixel at most.
            for step in -64..64 {
                same(&p, size * size_of(step), size * size_of(step + 1), 0.02);
            }
        }
    }

    /// Where only a part of an outline is seen, all its lines in there are what they
    /// are when it is cut whole, and those outside go around everything in there as
    /// often.
    #[test]
    fn an_outline_is_whole_where_it_is_seen() {
        let winds = |lines: &[[Point; 2]], p: Point| -> i32 {
            let of = |[a, b]: &[Point; 2]| {
                if (a.y <= p.y) == (b.y <= p.y) || a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x) >= p.x {
                    return 0;
                }
                if b.y > a.y { 1 } else { -1 }
            };
            lines.iter().map(of).sum()
        };
        let mut dice = Dice(0x6A09_E667_F3BC_C908);
        let (mut all, mut some) = (0, 0);
        for case in 0..3000 {
            let mut path = BezPath::new();
            for _ in 0..1 + (dice.next() * 3.0) as u32 {
                path.move_to(dice.point());
                for _ in 0..1 + (dice.next() * 12.0) as u32 {
                    match (dice.next() * 3.0) as u32 {
                        0 => path.line_to(dice.point()),
                        1 => path.quad_to(dice.point(), dice.point()),
                        _ => path.curve_to(dice.point(), dice.point(), dice.point()),
                    }
                }
                if dice.next() < 0.7 {
                    path.close_path();
                }
            }
            let size = 2f64.powf(-2.0 + 6.0 * dice.next());
            let seen = Rect::from_center_size(dice.point(), (60.0 * dice.next(), 60.0 * dice.next()));
            // (With these kept exactly.)
            let whole = super::cut(&path, size, MOST_EVER, 0.0).exact;
            let part = super::cut_for_view(&path, size, MOST_EVER, 0.0, Some(seen)).exact;
            (all, some) = (all + whole.len(), some + part.len());
            let bits = |l: &[Point; 2]| l.map(|p| [p.x.to_bits(), p.y.to_bits()]);
            let kept: std::collections::HashSet<_> = part.iter().map(bits).collect();
            for l in whole.iter().filter(|l| sides_of(**l, &seen) == 0) {
                assert!(
                    kept.contains(&bits(l)),
                    "case {case}: {l:?} in {seen:?} of {}",
                    path.to_svg()
                );
            }
            // (Each contour comes back to where it began.)
            let mut ends = std::collections::HashMap::new();
            for [a, b] in part.iter().map(bits) {
                *ends.entry(a).or_insert(0) += 1;
                *ends.entry(b).or_insert(0) -= 1;
            }
            assert!(ends.values().all(|n| *n == 0), "case {case}: {}", path.to_svg());
            for _ in 0..40 {
                let p = seen.origin() + Vec2::new(seen.width() * dice.next(), seen.height() * dice.next());
                let (a, b) = (winds(&whole, p), winds(&part, p));
                assert_eq!(a, b, "case {case}, {p:?} in {seen:?} at {size}: {}", path.to_svg());
            }
        }
        assert!(some * 2 < all, "{some} of {all} lines");
    }

    /// What is seen of a coast comes to few lines close to it, however long it is and
    /// far around it goes.
    #[test]
    fn what_goes_along_outside_is_a_few_lines() {
        let of = |k: usize| {
            let (sin, cos) = (k as f64 * std::f64::consts::TAU / 9000.0).sin_cos();
            let r = 5e5 * (1.0 + 0.01 * (k as f64 * 0.7).sin());
            Point::new(r * cos, r * sin)
        };
        let mut path = BezPath::new();
        path.move_to(of(100));
        (101..9100).for_each(|k| path.line_to(of(k)));
        path.close_path();
        // All around it, across its edge (where it starts, and elsewhere), beside it.
        for (at, most) in [
            (Point::ZERO, 6),
            (of(100), 40),
            (of(3000), 40),
            (Point::new(7e5, 7e5), 0),
        ] {
            let seen = Rect::from_center_size(at, (1000.0, 600.0));
            let cut = super::cut_for_view(&path, 1.0, MOST_EVER, f64::MAX, Some(seen));
            assert!(cut.lines.len() <= most, "{} lines around {at:?}", cut.lines.len());
            let far = cut.half[0].max(cut.half[1]);
            assert!(far < 20_000.0, "{far} px around {at:?}");
        }
    }

    /// What says how a path is painted says nothing of its outline.
    #[test]
    fn what_paints_a_path_leaves_its_outline_as_it_is() {
        let fmt = picture();
        for stroke in ["", r#""stroke": 6, "join": "round", "#] {
            for k in PAINTS
                .iter()
                .copied()
                .chain(["texture", "texture_scale", "texture_seed"])
            {
                assert!(paints(k));
                let n = node(&format!(
                    r#"{{"op": "path", "params": {{"d": "M0 0Q50 90 100 0T200 0Z", {stroke}"{k}": {{"expr": "1 + t"}}}}}}"#
                ));
                assert!(!outline_changes(&n) && is_steady(&n), "{k}");
                assert_eq!(outline_key(&n, 0.0), outline_key(&n, 0.7), "{k}");
                let of = |t: f64| filled_outline("a", &n, &fmt, t, 1.0, None).unwrap();
                assert_eq!(of(0.0), of(0.7), "{k}");
            }
        }
        // Its width changes that, but not the line it goes along; a morph that, too.
        let n = node(r#"{"op": "path", "params": {"d": "M0 0Q50 90 100 0", "stroke": {"expr": "1 + t"}}}"#);
        assert!(outline_changes(&n) && is_steady(&n) && is_stroked(&n, 0.0));
        let n = node(r#"{"op": "path", "params": {"d": "M0 0L9 9", "to": "M0 0L9 5", "morph": {"expr": "t"}}}"#);
        assert!(outline_changes(&n) && !is_steady(&n) && !is_stroked(&n, 0.0));
    }

    /// A step of sizes is the same for a size and a turn of it.
    #[test]
    fn sizes_are_told_apart_by_their_step() {
        for size in [
            0.1,
            0.5,
            2f64.sqrt() / 2.0,
            1.0,
            2f64.sqrt(),
            2.0,
            2.0 * 2f64.sqrt(),
            4.0,
            40.0,
        ] {
            let step = size_step(size);
            for i in 0..=3600 {
                let (sin, cos) = (i as f64 * 0.1f64.to_radians()).sin_cos();
                let turned = Affine([size * cos, size * sin, -size * sin, size * cos, 3.0, 4.0]);
                assert_eq!(
                    size_step(turned.stretch().0),
                    step,
                    "size {size} turned by {} degrees",
                    i as f64 * 0.1
                );
            }
            let back = size_of(step);
            assert!((back / size - 1.0).abs() < 0.6 / SIZE_STEPS, "{size} is seen as {back}");
        }
        assert_eq!(
            (strike_step(0), strike_step(1), strike_step(32), strike_step(33)),
            (0, 1, 1, 2)
        );
        assert_eq!((strike_step(-31), strike_step(-32), strike_step(-33)), (0, -1, -1));
        assert_eq!(
            (size_step(0.0), size_step(f64::INFINITY)),
            (size_step(1e-30), size_step(1e30))
        );
    }

    /// Polygons apart are one path of as many as aren't in one place.
    #[test]
    fn polygons_apart_are_each_their_own() {
        let doc = r#"{"op": "path", "params": {"kind": "polygon_points", "_apart": 4,
            "points": [0,0, 10,0, 10,10, 0,10, 5,5, 5,5, 5,5, 5,5, 20,0, 30,0, 30,10, 20,10]}}"#;
        let node: Node = serde_json::from_str(doc).unwrap();
        let path = local_path("p", &node, &picture(), 0.0).unwrap();
        let bounds: Vec<kurbo::Rect> = polylines(&path)
            .iter()
            .map(|l| {
                l.iter()
                    .skip(1)
                    .fold(kurbo::Rect::from_points(l[0], l[0]), |r, p| r.union_pt(*p))
            })
            .collect();
        assert_eq!(
            bounds,
            [kurbo::Rect::new(0., 0., 10., 10.), kurbo::Rect::new(20., 0., 30., 10.)]
        );
        // One the other way round over another: both are there, not neither.
        let doc = r#"{"op": "path", "params": {"kind": "polygon_points", "_apart": 4,
            "points": [0,0, 10,0, 10,10, 0,10, 5,0, 5,10, 15,10, 15,0]}}"#;
        let node: Node = serde_json::from_str(doc).unwrap();
        assert_eq!(
            local_path("p", &node, &picture(), 0.0)
                .unwrap()
                .winding(Point::new(7., 5.))
                .abs(),
            2
        );
    }

    #[test]
    fn trim_halves_length() {
        let p = BezPath::from_svg("M0 0 L100 0").unwrap();
        let t = trim(&p, 0.25, 0.75).unwrap();
        let segs: Vec<_> = t.segments().collect();
        assert_eq!(segs.len(), 1);
        assert!((segs[0].start().x - 25.0).abs() < 1e-6 && (segs[0].end().x - 75.0).abs() < 1e-6);
    }

    /// How many lines a path really comes to when it is cut. (Where n times
    /// a cubic's n-th falls an ulp short of the whole, kurbo ends the cubic
    /// with one more line, some 1e-15 px long, at its end: macOS's arcs did
    /// that. It draws nothing, and isn't counted.)
    fn cut(path: &BezPath, tolerance: f64) -> usize {
        let (mut lines, mut last, mut start) = (0, Point::ZERO, Point::ZERO);
        kurbo::flatten(path.iter(), tolerance, |el| match el {
            PathEl::MoveTo(p) => (last, start) = (p, p),
            PathEl::LineTo(p) => {
                lines += ((p - last).hypot() > tolerance * 1e-6) as usize;
                last = p;
            }
            PathEl::ClosePath => {
                lines += 1;
                last = start;
            }
            _ => {}
        });
        lines
    }

    fn picture() -> Format {
        Format {
            width: 640,
            height: 360,
            fps: 30.0,
            duration: 1.0,
            motion_blur: None,
        }
    }

    #[test]
    fn lines_are_counted_before_they_are_cut() {
        // (Whether it bends all along, so that the count is close.)
        let shapes = [
            ("M0 0L100 0 100 100Z", true),
            ("M0 0Q50 100 100 0T200 0", true),
            ("M0 0C0 100 100 100 100 0S200 -100 200 0Z", true),
            ("M50 0A50 50 0 1 1 -50 0A50 50 0 1 1 50 0Z", true),
            ("M0 0C300 10 -200 10 100 0", false),
            ("M0 0C0 0 100 0 100 0", false),
            ("M0 0C100 0 100 0 0 0Q-40 90 10 10L5 5", false),
        ];
        for (d, bends) in shapes {
            let shape = BezPath::from_svg(d).unwrap();
            // (And sizes an ulp or so apart, where kurbo's rounding differs.)
            let nudged = (0..40).map(|k| 0.3 * (1.0 + k as f64 * 1e-16));
            for size in [0.01, 0.3, 1.0, 30.0, 1e3, 1e5, 1e6].into_iter().chain(nudged) {
                let path = kurbo::Affine::scale(size) * &shape;
                for tolerance in [0.1, 0.02, 0.5] {
                    let (said, is) = (lines_of(&path, tolerance), cut(&path, tolerance) as f64);
                    assert!(said >= is, "{d} at {size}, cut to {tolerance}: {said} said, {is} made");
                    assert!(
                        !bends || said <= 3.0 * is + 12.0,
                        "{d} at {size}, cut to {tolerance}: {said} said, {is} made"
                    );
                }
            }
        }
        // What can't be drawn is no number of lines.
        for d in ["M0 0L2e9 0", "M0 0C0 0 -3e9 1 1 1", "M0 0Q1 1e30 2 2", "M0 1e100L1 1"] {
            assert_eq!(lines_of(&BezPath::from_svg(d).unwrap(), 0.1), f64::INFINITY, "{d}");
        }
        let nothing = BezPath::from_vec(vec![
            PathEl::MoveTo(Point::new(f64::NAN, 0.0)),
            PathEl::LineTo(Point::ZERO),
        ]);
        assert_eq!(lines_of(&nothing, 0.1), f64::INFINITY);
        assert_eq!(lines_of(&BezPath::new(), 0.1), 0.0);
    }

    /// Nodes that work on a curve in every way there is, each with the number
    /// `n` in it.
    fn with_a_number(n: &str) -> Vec<(&'static str, String)> {
        let blob = format!("M0 0C{n} 0 {n} {n} 0 {n}C-{n} {n} -{n} 0 0 0Z");
        let wave = format!("M0 0C{n} -{n} {n} {n} {n} 0");
        let path = |more: String| format!(r#"{{"op": "path", "params": {{{more}}}}}"#);
        let text = |more: String| format!(r#"{{"op": "text", "params": {{"text": "hello", {more}}}}}"#);
        vec![
            ("fill", path(format!(r#""d": "{blob}""#))),
            (
                "stroke",
                path(format!(
                    r#""d": "{wave}", "stroke": 9, "join": "round", "cap": "round""#
                )),
            ),
            ("dashes", path(format!(r#""d": "{wave}", "stroke": 9, "dash": [9, 4]"#))),
            ("wide stroke", path(format!(r#""d": "M0 0h9v9", "stroke": {n}"#))),
            (
                "trim",
                path(format!(r#""d": "{wave}", "trim_start": 0.2, "trim_end": 0.7"#)),
            ),
            ("rough edge", path(format!(r#""d": "{blob}", "rough": [4, 9]"#))),
            (
                "rough edge, scaled",
                path(format!(r#""d": "M0 0h900v900Z", "rough": [4, 9], "scale": {n}"#)),
            ),
            (
                "morph of unlike shapes",
                path(format!(r#""d": "{blob}", "to": "M0 0L{n} 9 9 9Z", "morph": 0.5"#)),
            ),
            (
                "morph of like shapes",
                path(format!(
                    r#""d": "{wave}", "to": "M0 0C{n} -{n} {n} {n} {n} 1", "morph": 0.5"#
                )),
            ),
            ("scaled up", path(format!(r#""d": "M0 0C9 -9 9 9 9 0Z", "scale": {n}"#))),
            ("circle", path(format!(r#""kind": "circle", "radius": {n}"#))),
            ("star", path(format!(r#""kind": "star", "sides": {n}, "radius": 9"#))),
            (
                "polygon",
                path(format!(r#""kind": "polygon", "sides": {n}, "radius": 9"#)),
            ),
            ("placed", path(format!(r#""d": "M0 0h9v9Z", "position": [{n}, 0]"#))),
            ("arc", path(format!(r#""d": "M0 0A{n} {n} 0 1 1 {n} {n}Z""#))),
            (
                "other states of a shape",
                path(format!(r#""d": "M0 0L9 9", "mix": "M0 0L9 10", "mix_by": {n}"#)),
            ),
            (
                "morph into an arc",
                path(format!(
                    r#""d": "M0 0h9v9Z", "to": "M0 0A{n} {n} 0 1 1 9 9Z", "morph": 0.5"#
                )),
            ),
            (
                "dashes, scaled",
                path(format!(
                    r#""d": "M0 0h9v9Z", "stroke": 4, "dash": [1e-3, 1e-3], "scale": {n}"#
                )),
            ),
            ("large text", text(format!(r#""size": {n}"#))),
            (
                "outlined text, scaled",
                text(format!(r#""size": 90, "stroke": 4, "scale": {n}"#)),
            ),
            ("text on a path", text(format!(r#""size": 40, "on_path": "{wave}""#))),
            (
                "underlined text",
                text(format!(
                    r##""size": {n}, "text": "a *b*", "markup": true, "em_underline": {n}"##
                )),
            ),
            (
                "highlighted text",
                text(format!(
                    r##""size": {n}, "text": "a *b*", "markup": true, "em_highlight": "#ff0000""##
                )),
            ),
        ]
    }

    #[test]
    fn what_is_too_large_is_refused_before_it_is_begun() {
        let mut fonts = Fonts::new();
        let mut draw = |json: &str| {
            let n = node(json);
            match n.op.as_str() {
                "text" => text_node("n", &n, &picture(), 0.0, Affine::IDENTITY, &mut fonts, Path::new(".")),
                _ => path("n", &n, &picture(), 0.0, Affine::IDENTITY),
            }
            .map(|g| g.count())
        };
        let begun = std::time::Instant::now();
        for n in [
            "1e10", "1e13", "1e15", "1e16", "1e18", "1e24", "1e30", "1e38", "1e48", "1e60", "1e100", "1e300",
        ] {
            for (kind, json) in with_a_number(n) {
                let drawn = draw(&json);
                assert!(
                    matches!(&drawn, Err(GeomError::Endless(id)) if id == "n"),
                    "{kind} with {n}: {drawn:?}"
                );
            }
        }
        // (None of it is worked on.)
        assert!(begun.elapsed().as_secs() < 20, "{:?}", begun.elapsed());
        // What is large and can be drawn still is.
        for (kind, json) in with_a_number("1e4") {
            let drawn = draw(&json);
            assert!(drawn.is_ok(), "{kind}: {drawn:?}");
        }
    }

    #[test]
    fn a_drawing_comes_to_no_more_lines_than_its_thread_may() {
        let many = |n: usize| {
            let d = format!("M0 0{}", "L9 0L9 9L0 9L0 0".repeat(n / 4));
            path(
                "n",
                &node(&format!(r#"{{"op": "path", "params": {{"d": "{d}"}}}}"#)),
                &picture(),
                0.0,
                Affine::IDENTITY,
            )
        };
        most_lines(1000);
        let (few, lots) = (many(400), many(1600));
        most_lines(usize::MAX);
        assert!(few.is_ok_and(|g| g.count() >= 400));
        assert!(matches!(lots, Err(GeomError::Endless(_))));
        assert!(many(1600).is_ok());
    }

    #[test]
    fn edges_that_are_worked_on_are_not_endless() {
        let large = |n: &str| BezPath::from_svg(&format!("M0 0C{n} 0 {n} {n} 0 {n}Z")).unwrap();
        // (As it was: what draws it says that it is too large.)
        assert_eq!(crate::rough::rough(&large("1e16"), 5.0, 1.0, 1).elements().len(), 3);
        assert!(crate::rough::rough(&large("100"), 5.0, 1.0, 1).elements().len() > 100);
        for d in [
            "M0 0C1e16 0 1e16 1e16 0 1e16Z",
            "M0 0C1e30 0 1e30 1e30 0 1e30Z",
            "M0 0h1e300Z",
            "M0 0A1e48 1e48 0 1 1 1e48 1e48Z",
            "M0 0A1e60 1e60 0 1 1 9 9Z",
        ] {
            let why = outline(d).unwrap_err();
            assert!(why.contains("too large to draw"), "{d}: {why}");
        }
        assert_eq!(outline("M0 0h9v9Z").unwrap().len(), 1);
        assert!(ArcPath::new(&large("1e16")).is_err());
        assert!(ArcPath::new(&large("300")).is_ok());
        assert!(trim(&large("1e16"), 0.1, 0.9).is_err());
    }

    #[test]
    fn text_shapes_and_lays_out() {
        let n = node(r#"{"op":"text","params":{"text":"Hi there","size":40,"position":[10,10]}}"#);
        let fmt = Format {
            width: 400,
            height: 100,
            fps: 30.0,
            duration: 1.0,
            motion_blur: None,
        };
        let mut fonts = Fonts::new();
        let g = text_node("t", &n, &fmt, 0.0, Affine::IDENTITY, &mut fonts, Path::new(".")).unwrap();
        assert!(g.count() > 20, "{}", g.count());
        // Every letter and the space: what `reveal` counts.
        assert_eq!(g.units, 8);
        assert!(
            g.bounds[0] >= 10.0 && g.bounds[1] >= 10.0 && g.bounds[2] < 400.0,
            "{:?}",
            g.bounds
        );
    }
}

#[cfg(test)]
mod emoji_tests {
    use super::*;

    #[test]
    fn a_path_is_in_a_folder_or_not() {
        let under = |p: &str, base: &str| is_under(Path::new(p), Path::new(base));
        assert!(under("/job/fonts/a.ttf", "/job") && under("fonts/a.ttf", "") && under("in/a.ttf", "in"));
        assert!(!under("/etc/a.ttf", "/job") && !under("/etc/a.ttf", "") && !under("/job/../etc/a.ttf", "/job"));
        assert!(!under("../a.ttf", "") && !under("in/../../a.ttf", "in") && !under("/jobs/a.ttf", "/job"));
    }

    /// In a film that uses packs, a font file is opened and a font fetched
    /// only if the film itself names it.
    #[test]
    fn only_what_a_film_names_itself_is_read_for_a_font() {
        let dir = std::env::temp_dir().join(format!("ultrafast-own-fonts-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("fonts")).unwrap();
        let file = dir.join("fonts/Brand.ttf");
        std::fs::write(&file, include_bytes!("../fonts/InstrumentSerif-Regular.ttf")).unwrap();
        let abs = file.to_string_lossy().into_owned();
        let own = |words: &[&str]| Some(Arc::new(words.iter().map(|w| w.to_string()).collect::<Vec<_>>()));
        let mut f = Fonts::new();
        // A film without packs names what it likes.
        assert!(f.resolve("fonts/Brand.ttf", 400, false, &dir).is_ok());
        assert!(f.resolve(&abs, 400, false, &dir).is_ok());
        // With packs, what it doesn't name is refused, though it was read
        // for another film before; in a list, joined, or by any other name.
        f.set_own(own(&[
            "a title",
            "[hi]{font='other.otf'}",
            "fonts/Brand.ttfx",
            "xfonts/Brand.ttf",
        ]));
        for name in [
            "fonts/Brand.ttf",
            &abs,
            "Inter, fonts/Brand.ttf",
            "'fonts/Brand.ttf'",
            "Brand.ttf",
            "./fonts/Brand.ttf",
            ".ttf",
        ] {
            let e = f.resolve(name, 400, false, &dir).unwrap_err();
            assert!(e.contains("a pack names a font file"), "{name}: {e}");
        }
        // What it does name, in whatever it says, works as ever.
        for (words, name) in [
            (own(&["fonts/Brand.ttf"]), "fonts/Brand.ttf"),
            (own(&["Poppins, fonts/Brand.ttf"]), "Poppins, fonts/Brand.ttf"),
            (own(&["[hi]{font=\"fonts/Brand.ttf\" weight=700}"]), "fonts/Brand.ttf"),
            (own(&["[hi]{font=fonts/Brand.ttf}"]), "fonts/Brand.ttf"),
            (own(&[abs.as_str()]), abs.as_str()),
        ] {
            f.set_own(words.clone());
            // (Not a name that is part of it.)
            assert!(f.resolve("Brand.ttf", 400, false, &dir).is_err());
            let _ = f.ensure_family("No Such Family Of A Pack");
            assert!(
                f.resolve(name, 400, false, &dir).is_ok() || name.contains("Poppins"),
                "{words:?}"
            );
        }
        // No family is asked for that only a pack names, and it isn't
        // remembered as missing.
        f.set_own(own(&["a title"]));
        assert!(!f.lacks("No Such Family Of A Pack") && !f.ensure_family("No Such Family Of A Pack"));
        assert!(!f.families.contains_key("no such family of a pack"));
        f.set_own(own(&["set in No Such Family Of A Pack"]));
        assert!(f.lacks("No Such Family Of A Pack"));
        // The fonts that come with ultrafast are always there.
        f.set_own(own(&[]));
        for name in ["ultrafast:sans", "ultrafast:serif", "", "serif"] {
            assert!(f.resolve(name, 400, false, &dir).is_ok(), "{name}");
        }
        f.set_own(None);
        assert!(f.resolve("fonts/Brand.ttf", 400, false, &dir).is_ok());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn color_emoji_have_bitmaps() {
        let mut f = Fonts::new();
        let Some(face) = f.emoji_face('\u{1F525}') else {
            eprintln!("no color emoji face installed");
            return;
        };
        if !f.has_color_bitmaps(face) {
            // Windows' Segoe UI Emoji draws color with COLR layers, not
            // bitmaps: its emoji come out as plain outlines for now.
            eprintln!("the installed emoji face has no color bitmaps");
            return;
        }
        let (data, index) = f.face_data(face).unwrap();
        let tf = rustybuzz::ttf_parser::Face::parse(&data, index).unwrap();
        let gid = tf.glyph_index('\u{1F525}').unwrap();
        eprintln!(
            "face {:?} glyph {:?} tables sbix {} cbdt {}",
            f.db().face(face).map(|x| x.families.clone()),
            gid,
            tf.tables().sbix.is_some(),
            tf.tables().cbdt.is_some()
        );
        let raw = tf.glyph_raster_image(gid, 80);
        eprintln!(
            "raw: {:?}",
            raw.map(|r| (r.x, r.y, r.width, r.height, r.pixels_per_em, r.format))
        );
        let b = f.glyph_bitmap(face, gid.0, 80.0);
        eprintln!("bitmap: {:?}", b.as_ref().map(|b| (b.width, b.height, b.place)));
        assert!(b.is_some());
    }
}
