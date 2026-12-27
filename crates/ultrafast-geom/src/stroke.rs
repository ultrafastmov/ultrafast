//! Strokes cut into lines.
//!
//! What a stroke fills is cut straight from the line it goes along: its two
//! sides are half its width off that line, and all three are halved together
//! until neither the line nor the way it turns is off by more than can be seen
//! (as [`crate::geom`] halves the curves of an outline: nothing jumps as the
//! size changes). So a stroke whose width changes, or whose line bends, comes
//! to the same lines at several instants, each of which goes from where one of
//! them has it to where the next does; and there are no more of them than show.

use crate::geom::{CUT, Curve, Endless, MOST_HALVINGS, grown};
use kurbo::{BezPath, Cap, Join, PathEl, Point, Rect, Stroke, Vec2};

/// How many times half its width a corner's tip may be from it (squared):
/// with one farther out it is cut off.
const MITER: f64 = 16.0;

/// How short (in tolerances) a piece of a line is that turns on the spot.
const SPOT: f64 = 0.1;

/// How finely a stroke is cut.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Fine {
    /// Texels per unit it is seen at.
    pub size: f64,
    /// How far (units) its sides may be apart at a corner that isn't drawn.
    pub seam: f64,
    /// The most lines it may come to.
    pub most: usize,
}

/// What strokes with these `pens` fill along `paths`, cut into lines: one
/// stroke at `N` instants, as the same lines at each. None when it is made of
/// other pieces at one of them. (Dashes have to be cut into the paths already.)
/// What doesn't reach into `seen`, a part of the paths' space, is left out.
pub(crate) fn cut<const N: usize>(
    paths: [&BezPath; N],
    pens: [&Stroke; N],
    fine: Fine,
    seen: Option<Rect>,
) -> Result<Option<[Vec<[Point; 2]>; N]>, Endless> {
    let all = paths.map(BezPath::elements);
    if all.iter().any(|e| e.len() != all[0].len()) {
        return Ok(None);
    }
    let half = pens.map(|p| p.width / 2.0);
    let widest = half.iter().fold(0.0, |a: f64, b| a.max(*b));
    let mut s = Strokes {
        half,
        join: pens[0].join,
        caps: [pens[0].start_cap, pens[0].end_cap],
        scale: fine.size / CUT,
        spot: (SPOT * CUT / fine.size).powi(2),
        seam: fine.seam,
        same: paths.iter().all(|p| std::ptr::eq(*p, paths[0])),
        // (As far as a tip or the corner of a square end may be out.)
        seen: seen.map(|r| {
            let far = widest * if pens[0].join == Join::Miter { MITER.sqrt() } else { 1.5 };
            r.inflate(far, far)
        }),
        start: [Point::ZERO; N],
        last: [Point::ZERO; N],
        way: [Vec2::ZERO; N],
        first: None,
        closed: false,
        gap: false,
        unlike: false,
        sides: Default::default(),
        lines: std::array::from_fn(|_| Vec::new()),
    };
    for i in 0..all[0].len() {
        let to = all.map(|e| Piece::of(&e[i]));
        if to.iter().any(|p| p.kind != to[0].kind) {
            return Ok(None);
        }
        let next = &all[0][i + 1..];
        match to[0].kind {
            Kind::Move => {
                s.end();
                s.begin(to.map(|p| p.to[2]), next);
            }
            Kind::Close => {
                s.piece(Kind::Line, s.start.map(|p| [p; 3]));
                s.close();
                s.begin(s.start, next);
            }
            kind => s.piece(kind, to.map(|p| p.to)),
        }
        if s.unlike {
            return Ok(None);
        }
        if s.count() >= fine.most {
            return Err(Endless);
        }
    }
    s.end();
    match s.count() >= fine.most {
        true => Err(Endless),
        false => Ok(Some(s.lines)),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Move,
    Line,
    Quad,
    Cubic,
    Close,
}

/// An element of a path: its points, the last of them where it leads.
struct Piece {
    kind: Kind,
    to: [Point; 3],
}

impl Piece {
    fn of(e: &PathEl) -> Piece {
        let (kind, to) = match *e {
            PathEl::MoveTo(p) => (Kind::Move, [p; 3]),
            PathEl::LineTo(p) => (Kind::Line, [p; 3]),
            PathEl::QuadTo(a, p) => (Kind::Quad, [a, a, p]),
            PathEl::CurveTo(a, b, p) => (Kind::Cubic, [a, b, p]),
            PathEl::ClosePath => (Kind::Close, [Point::ZERO; 3]),
        };
        Piece { kind, to }
    }
}

/// A place on the line a stroke goes along.
#[derive(Clone, Copy)]
struct Spot {
    at: Point,
    /// How the line goes on there, and how that changes: its first and its
    /// second derivative.
    goes: Vec2,
    bends: Vec2,
    /// Which way it goes: of length 1.
    way: Vec2,
}

/// Such a place at each instant, and the points its two sides are drawn
/// through there.
#[derive(Clone, Copy)]
struct Place<const N: usize> {
    on: [Spot; N],
    sides: [[Point; N]; 2],
}

/// `v` made as long as 1, if it leads anywhere.
fn unit(v: Vec2) -> Option<Vec2> {
    let long = v.hypot();
    (long > 0.0 && long.is_finite()).then(|| v / long)
}

/// How far the end of a line of length 1 is off the straight way, at most, while
/// that turns, where its way at the end is `far` from the one at the start (or
/// the sum of that for the parts of the turn).
fn swing(far: f64) -> f64 {
    let half = 0.25 * far * far;
    match half < 1.0 {
        true => 1.0 - (1.0 - half).sqrt(),
        false => half,
    }
}

/// By how much `a` turns to be `b`.
fn angle(a: Vec2, b: Vec2) -> f64 {
    a.cross(b).atan2(a.dot(b))
}

/// What is square to the way `way`, `half` long.
fn across(way: Vec2, half: f64) -> Vec2 {
    Vec2::new(-way.y, way.x) * half
}

/// Strokes being cut. One goes along one of its sides (what is [`across`] taken
/// away from the line) and comes back on the other.
struct Strokes<const N: usize> {
    /// Half their width.
    half: [f64; N],
    join: Join,
    /// How they start and end.
    caps: [Cap; 2],
    /// Tolerances per unit.
    scale: f64,
    /// How short (units, squared) a piece is that turns on the spot.
    spot: f64,
    seam: f64,
    /// The line they go along is the same one at all instants.
    same: bool,
    /// Where that has to come for any of them to be seen.
    seen: Option<Rect>,
    /// Where the subpath started, where it is now, and which way it goes there.
    start: [Point; N],
    last: [Point; N],
    way: [Vec2; N],
    /// Which way its first piece goes, if that is seen.
    first: Option<[Vec2; N]>,
    /// It is closed in the end.
    closed: bool,
    /// Some of it was left out so far.
    gap: bool,
    /// They are not made of the same lines.
    unlike: bool,
    /// The sides of what is being drawn, from its start.
    sides: [Vec<[Point; N]>; 2],
    lines: [Vec<[Point; 2]>; N],
}

impl<const N: usize> Strokes<N> {
    fn count(&self) -> usize {
        self.lines[0].len() + self.sides[0].len() + self.sides[1].len()
    }

    /// Something of each instant: worked out once where they have one line.
    fn each<T: Copy>(&self, mut of: impl FnMut(usize) -> T) -> [T; N] {
        let first = of(0);
        std::array::from_fn(|k| if k == 0 || self.same { first } else { of(k) })
    }

    fn sides_at(&self, at: [Point; N], way: [Vec2; N]) -> [[Point; N]; 2] {
        let off: [Vec2; N] = std::array::from_fn(|k| across(way[k], self.half[k]));
        [
            std::array::from_fn(|k| at[k] - off[k]),
            std::array::from_fn(|k| at[k] + off[k]),
        ]
    }

    fn push(&mut self, [there, back]: [[Point; N]; 2]) {
        self.sides[0].push(there);
        self.sides[1].push(back);
    }

    /// Begins a subpath at `at`, which goes on with `next`.
    fn begin(&mut self, at: [Point; N], next: &[PathEl]) {
        let ends = |e: &&PathEl| matches!(e, PathEl::MoveTo(_) | PathEl::ClosePath);
        self.closed = matches!(next.iter().find(ends), Some(PathEl::ClosePath));
        (self.start, self.last, self.first, self.gap) = (at, at, None, false);
    }

    /// Ends an open subpath.
    fn end(&mut self) {
        self.draw([!self.gap, true]);
    }

    /// Closes a subpath, which is back where it started.
    fn close(&mut self) {
        if self.sides[0].is_empty() {
            return;
        }
        if let Some(way) = self.first {
            self.corner(self.start, way);
        }
        if self.gap {
            self.draw([false; 2]);
            return;
        }
        let [there, back] = &mut self.sides;
        back.reverse();
        for side in [there, back] {
            ring(&mut self.lines, side);
            side.clear();
        }
    }

    /// Draws what was begun: along one side and back on the other, with these of
    /// its ends (the others are cut off straight).
    fn draw(&mut self, ends: [bool; 2]) {
        let [mut there, mut back] = std::mem::take(&mut self.sides);
        if let (Some(&from), Some(&to)) = (there.last(), back.last()) {
            if ends[1] {
                self.cap(&mut there, self.last, self.way, [from, to], self.caps[1]);
            }
            let (from, to) = (back[0], there[0]);
            there.extend(back.iter().rev());
            if ends[0] {
                // (Seen from its end, it ends there.)
                let way = self.first.expect("begun with it").map(|w| -w);
                self.cap(&mut there, self.start, way, [from, to], self.caps[0]);
            }
            ring(&mut self.lines, &there);
        }
        there.clear();
        back.clear();
        self.sides = [there, back];
    }

    /// The end of a stroke that came to `at` going `way`, from one of its sides
    /// around to the other.
    fn cap(&self, out: &mut Vec<[Point; N]>, at: [Point; N], way: [Vec2; N], ends: [[Point; N]; 2], cap: Cap) {
        match cap {
            Cap::Butt => {}
            Cap::Square => {
                for end in ends {
                    out.push(std::array::from_fn(|k| end[k] + way[k] * self.half[k]));
                }
            }
            Cap::Round => {
                let off = way.map(|w| across(w, 1.0));
                self.arc(at).cut(
                    out,
                    (off.map(|v| -v), ends[0]),
                    (off, ends[1]),
                    [std::f64::consts::PI; N],
                    0,
                );
            }
        }
    }

    fn arc(&self, at: [Point; N]) -> Arcs<N> {
        Arcs {
            at,
            radius: self.half,
            scale: self.scale,
        }
    }

    /// Goes on from where it is, over a line or a curve of these points.
    fn piece(&mut self, kind: Kind, to: [[Point; 3]; N]) {
        let from = self.last;
        self.last = to.map(|p| p[2]);
        let goes: [bool; N] = std::array::from_fn(|k| to[k].iter().any(|p| *p != from[k]));
        if goes.contains(&false) {
            // (A line that isn't there yet at one of the instants.)
            self.unlike |= goes.contains(&true);
            return;
        }
        let p: [[Point; 4]; N] = std::array::from_fn(|k| [from[k], to[k][0], to[k][1], to[k][2]]);
        if self.is_away(&p) {
            self.draw([!self.gap && !self.closed, false]);
            self.gap = true;
            return;
        }
        let ways = self.each(|k| ways(&p[k]));
        let (way, end) = (ways.map(|w| w[0]), ways.map(|w| w[1]));
        match self.sides[0].is_empty() {
            true => self.push(self.sides_at(from, way)),
            false => self.corner(from, way),
        }
        if !self.gap && self.first.is_none() {
            self.first = Some(way);
        }
        self.way = end;
        let sides = self.sides_at(self.last, end);
        if kind == Kind::Line {
            self.push(sides);
            return;
        }
        let of: [Curve; N] = self.each(|k| Curve::new(p[k], kind == Kind::Quad));
        // (How it goes on is how far its next point is, times how many are to
        // come.)
        let many = if kind == Kind::Quad { 2.0 } else { 3.0 };
        let spot = |k: usize, i: usize, way: Vec2| Spot {
            at: p[k][3 * i],
            goes: (p[k][2 * i + 1] - p[k][2 * i]) * many,
            bends: of[k].bend[i],
            way,
        };
        let drawn = [0, 1].map(|s| *self.sides[s].last().expect("begun"));
        let from = Place {
            on: self.each(|k| spot(k, 0, way[k])),
            sides: drawn,
        };
        let to = Place {
            on: self.each(|k| spot(k, 1, end[k])),
            sides,
        };
        let turns = of.map(|c| c.bend[1] - c.bend[0]);
        self.halve(&turns, &from, &to, 1.0, 0);
    }

    /// Whether nothing of a piece with these points is seen.
    fn is_away(&self, p: &[[Point; 4]; N]) -> bool {
        self.seen.is_some_and(|r| {
            let mut b = Rect::from_points(p[0][0], p[0][0]);
            p.iter().flatten().for_each(|p| b = b.union_pt(*p));
            b.x1 < r.x0 || b.x0 > r.x1 || b.y1 < r.y0 || b.y0 > r.y1
        })
    }

    /// Whether nothing is seen between two places on a curve that is so far off the
    /// straight way there.
    fn is_past(&self, from: &Place<N>, to: &Place<N>, far: &[(f64, f64); N]) -> bool {
        self.seen.is_some_and(|r| {
            let mut b = Rect::from_points(from.on[0].at, to.on[0].at);
            for k in 0..N {
                let of = Rect::from_points(from.on[k].at, to.on[k].at);
                b = b.union(of.inflate(far[k].0, far[k].0));
            }
            b.x1 < r.x0 || b.x0 > r.x1 || b.y1 < r.y0 || b.y0 > r.y1
        })
    }

    /// The sides between two places on a curve that are `step` of it apart, and
    /// whose third derivative is `third`.
    fn halve(&mut self, third: &[Vec2; N], from: &Place<N>, to: &Place<N>, step: f64, depth: u32) {
        let eighth = step * step / 8.0;
        // How it goes on halfway if it went on evenly: it turns no more than on
        // the way over that.
        let over = self.each(|k| from.on[k].goes + from.on[k].bends * (step / 2.0));
        // How far the line itself is off at most, and how far what is square to it
        // swings.
        let far = self.each(|k| {
            let (a, b) = (&from.on[k], &to.on[k]);
            let bent = a.bends.hypot2().max(b.bends.hypot2()).sqrt() * eighth;
            let turned = match (third[k] == Vec2::ZERO, unit(over[k])) {
                (true, _) => (b.way - a.way).hypot(),
                (false, Some(over)) => (over - a.way).hypot() + (b.way - over).hypot(),
                (false, None) => 2.0,
            };
            (bent, swing(turned))
        });
        let off: [f64; N] = std::array::from_fn(|k| (far[k].0 + self.half[k] * far[k].1) * self.scale);
        // (Not a number: no halves.)
        if !off.iter().any(|off| *off > 1.0) || depth == MOST_HALVINGS || self.is_past(from, to, &far) {
            self.push(to.sides);
            return;
        }
        // It turns, and hardly gets on.
        let short = |k: usize| {
            let most = [from.on[k].goes, over[k], to.on[k].goes].map(Vec2::hypot2);
            most.into_iter().fold(0.0, f64::max) * step * step <= self.spot
        };
        if self.each(short).iter().all(|s| *s) {
            let by = self.each(|k| {
                let (a, b) = (from.on[k].way, to.on[k].way);
                unit(over[k]).map_or(angle(a, b), |over| angle(a, over) + angle(over, b))
            });
            let [was, way] = [from, to].map(|p| p.on.map(|s| s.way));
            self.turn(to.on.map(|s| s.at), was, way, by, to.sides);
            return;
        }
        let on = self.each(|k| {
            let (a, b) = (&from.on[k], &to.on[k]);
            let bends = (a.bends + b.bends) * 0.5;
            let goes = (a.goes + b.goes) * 0.5 - third[k] * eighth;
            Spot {
                at: a.at.midpoint(b.at) - bends * eighth,
                goes,
                bends,
                // (Where it stands still it is about to go the way it bends.)
                way: unit(goes).or(unit(bends)).unwrap_or(a.way),
            }
        });
        let mut sides = self.sides_at(on.map(|s| s.at), on.map(|s| s.way));
        for (s, side) in sides.iter_mut().enumerate() {
            for (k, p) in side.iter_mut().enumerate() {
                let flat = from.sides[s][k].midpoint(to.sides[s][k]);
                *p = flat + (*p - flat) * grown(off[k]);
            }
        }
        let mid = Place { on, sides };
        self.halve(third, from, &mid, step / 2.0, depth + 1);
        self.halve(third, &mid, to, step / 2.0, depth + 1);
    }

    /// Goes on `way` from `at`, where it is.
    fn corner(&mut self, at: [Point; N], way: [Vec2; N]) {
        let was = self.way;
        let turns = self.each(|k| (was[k].cross(way[k]), was[k].dot(way[k])));
        let apart = |k: usize| (way[k] - was[k]).hypot() * self.half[k];
        if (0..N).all(|k| turns[k].1 > 0.0 && apart(k) <= self.seam) {
            return;
        }
        let ends = self.sides_at(at, way);
        match self.join {
            Join::Bevel => {}
            Join::Round => {
                let by = self.each(|k| turns[k].0.atan2(turns[k].1));
                self.turn(at, was, way, by, ends);
                return;
            }
            Join::Miter => {
                let tip = turns.map(|(_, dot)| 2.0 < (1.0 + dot) * MITER);
                if tip.iter().any(|t| *t != tip[0]) {
                    self.unlike = true;
                    return;
                }
                // How far the tip is in front of what cuts it off.
                let out = |k: usize| {
                    let dot = turns[k].1;
                    self.half[k] * (1.0 - dot) / (2.0 + 2.0 * dot).sqrt()
                };
                if tip[0] && (0..N).any(|k| out(k) > self.seam) {
                    let tips: [Point; N] = std::array::from_fn(|k| {
                        let both = across(was[k] + way[k], self.half[k]) / (1.0 + turns[k].1);
                        if turns[k].0 > 0.0 { at[k] - both } else { at[k] + both }
                    });
                    // (The side it turns to goes by the corner itself.)
                    let pick = |there: bool| -> [Point; N] {
                        std::array::from_fn(|k| if (turns[k].0 > 0.0) == there { tips[k] } else { at[k] })
                    };
                    self.push([pick(true), pick(false)]);
                }
            }
        }
        self.push(ends);
    }

    /// Turns `by` at `at`, from the way `was` to `way`, until its sides are at
    /// `ends`: around on the outer side, straight on the other.
    fn turn(&mut self, at: [Point; N], was: [Vec2; N], way: [Vec2; N], by: [f64; N], ends: [[Point; N]; 2]) {
        let left = by[0] > 0.0;
        if by.iter().any(|b| (*b > 0.0) != left) {
            self.unlike = true;
            return;
        }
        let (outer, inner, sign) = if left { (0, 1, -1.0) } else { (1, 0, 1.0) };
        self.sides[inner].push(ends[inner]);
        let arc = self.arc(at);
        let side = &mut self.sides[outer];
        let from = *side.last().expect("begun");
        let off = |way: [Vec2; N]| way.map(|w| across(w, sign));
        arc.cut(side, (off(was), from), (off(way), ends[outer]), by, 0);
    }
}

/// Which way a line or a curve goes at its start and its end. (Where a control
/// point is its own end, the next one says.)
fn ways(p: &[Point; 4]) -> [Vec2; 2] {
    let first = |all: [Vec2; 3]| {
        let far = all.into_iter().find(|v| v.hypot2() > 1e-12);
        far.or(all.into_iter().rev().find(|v| *v != Vec2::ZERO))
            .and_then(unit)
            .unwrap_or(Vec2::new(1.0, 0.0))
    };
    [
        first([p[1] - p[0], p[2] - p[0], p[3] - p[0]]),
        first([p[3] - p[2], p[3] - p[1], p[3] - p[0]]),
    ]
}

/// Arcs about a point, one at each instant.
struct Arcs<const N: usize> {
    at: [Point; N],
    radius: [f64; N],
    /// Tolerances per unit.
    scale: f64,
}

impl<const N: usize> Arcs<N> {
    /// The points after `from` as far as `to` (which way each is from the middle,
    /// and where it is drawn), which is `by` further around.
    fn cut(
        &self,
        out: &mut Vec<[Point; N]>,
        from: ([Vec2; N], [Point; N]),
        to: ([Vec2; N], [Point; N]),
        by: [f64; N],
        depth: u32,
    ) {
        // (Halfway between two ways is their sum, but for a large turn.)
        let large = by.iter().any(|b| b.abs() > 2.0);
        let sum: [Vec2; N] = std::array::from_fn(|k| from.0[k] + to.0[k]);
        let cos: [f64; N] = std::array::from_fn(|k| match large {
            true => (by[k] / 2.0).cos(),
            false => sum[k].hypot() / 2.0,
        });
        let off: [f64; N] = std::array::from_fn(|k| self.radius[k] * (1.0 - cos[k]) * self.scale);
        if !off.iter().any(|off| *off > 1.0) || depth == MOST_HALVINGS {
            out.push(to.1);
            return;
        }
        let by = by.map(|b| b / 2.0);
        let way: [Vec2; N] = std::array::from_fn(|k| match large {
            true => {
                let ((sin, cos), v) = (by[k].sin_cos(), from.0[k]);
                Vec2::new(v.x * cos - v.y * sin, v.x * sin + v.y * cos)
            }
            false => sum[k] / (2.0 * cos[k]),
        });
        let at: [Point; N] = std::array::from_fn(|k| {
            let flat = from.1[k].midpoint(to.1[k]);
            flat + (self.at[k] + way[k] * self.radius[k] - flat) * grown(off[k])
        });
        self.cut(out, from, (way, at), by, depth + 1);
        self.cut(out, (way, at), to, by, depth + 1);
    }
}

/// The lines through these points and back to the first.
fn ring<const N: usize>(lines: &mut [Vec<[Point; 2]>; N], points: &[[Point; N]]) {
    let Some(first) = points.first() else { return };
    let mut last = first;
    for p in points[1..].iter().chain([first]) {
        if p != last {
            (0..N).for_each(|k| lines[k].push([last[k], p[k]]));
        }
        last = p;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::size_of;

    /// Numbers that look random, the same each time.
    struct Dice(u64);

    impl Dice {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        fn point(&mut self, far: f64) -> Point {
            Point::new((self.next() - 0.5) * far, (self.next() - 0.5) * far)
        }
    }

    fn fine(size: f64) -> Fine {
        Fine {
            size,
            seam: CUT * 0.1 / size,
            most: 1 << 24,
        }
    }

    fn one(path: &BezPath, pen: &Stroke, size: f64) -> Vec<[Point; 2]> {
        let [lines] = cut([path], [pen], fine(size), None).unwrap().unwrap();
        lines
    }

    /// The lines of an outline as `kurbo` makes it, cut finely.
    fn by_kurbo(path: &BezPath, pen: &Stroke, size: f64) -> Vec<[Point; 2]> {
        let filled = kurbo::stroke(path.iter(), pen, &Default::default(), 0.001 / size);
        let (mut lines, mut start, mut last) = (Vec::new(), Point::ZERO, Point::ZERO);
        kurbo::flatten(filled.iter(), 0.002 / size, |e| match e {
            PathEl::MoveTo(p) => (start, last) = (p, p),
            PathEl::LineTo(p) => {
                lines.push([last, p]);
                last = p;
            }
            PathEl::ClosePath => {
                lines.push([last, start]);
                last = start;
            }
            _ => unreachable!(),
        });
        lines
    }

    /// How often lines go around a point.
    fn winds(lines: &[[Point; 2]], p: Point) -> i32 {
        let of = |[a, b]: &[Point; 2]| {
            if (a.y <= p.y) == (b.y <= p.y) || a.x + (p.y - a.y) / (b.y - a.y) * (b.x - a.x) >= p.x {
                return 0;
            }
            if b.y > a.y { 1 } else { -1 }
        };
        lines.iter().map(of).sum()
    }

    /// How far a point is from the nearest of some lines.
    fn near(lines: &[[Point; 2]], p: Point) -> f64 {
        let of = |[a, b]: &[Point; 2]| {
            let (way, to) = (*b - *a, p - *a);
            let t = match way.hypot2() {
                0.0 => 0.0,
                long => (to.dot(way) / long).clamp(0.0, 1.0),
            };
            (to - way * t).hypot()
        };
        lines.iter().map(of).fold(f64::MAX, f64::min)
    }

    fn pens() -> impl Iterator<Item = (Join, Cap)> {
        let joins = [Join::Miter, Join::Round, Join::Bevel];
        let caps = [Cap::Butt, Cap::Round, Cap::Square];
        joins.into_iter().flat_map(move |j| caps.map(|c| (j, c)))
    }

    /// A line of a few pieces, straight or bent, open or closed.
    fn path(dice: &mut Dice, far: f64) -> BezPath {
        let mut p = BezPath::new();
        for _ in 0..1 + (dice.next() * 2.0) as u32 {
            p.move_to(dice.point(far));
            for _ in 0..1 + (dice.next() * 4.0) as u32 {
                match (dice.next() * 3.0) as u32 {
                    0 => p.line_to(dice.point(far)),
                    1 => p.quad_to(dice.point(far), dice.point(far)),
                    _ => p.curve_to(dice.point(far), dice.point(far), dice.point(far)),
                }
            }
            if dice.next() < 0.4 {
                p.close_path();
            }
        }
        p
    }

    #[test]
    fn a_stroke_fills_what_its_outline_does() {
        let mut dice = Dice(0x9E37_79B9_7F4A_7C15);
        let (mut looked, mut bad) = (0, Vec::new());
        for case in 0..900 {
            let (join, cap) = pens().nth(case % 9).unwrap();
            let far = 200.0;
            let width = 10f64.powf(-0.7 + 2.0 * dice.next());
            let size = 2f64.powf(-2.0 + 5.0 * dice.next());
            let pen = Stroke::new(width).with_join(join).with_caps(cap);
            let path = path(&mut dice, far);
            let (ours, theirs) = (one(&path, &pen, size), by_kurbo(&path, &pen, size));
            for _ in 0..300 {
                // (Most of them close to an edge.)
                let p = match dice.next() < 0.3 {
                    true => dice.point(far * 1.2),
                    false => {
                        let l = theirs[(dice.next() * theirs.len() as f64) as usize];
                        l[0].lerp(l[1], dice.next()) + dice.point(1.0 / size).to_vec2()
                    }
                };
                looked += 1;
                if (winds(&ours, p) != 0) != (winds(&theirs, p) != 0) {
                    let off = near(&ours, p).min(near(&theirs, p)) * size;
                    if off > 0.05 {
                        bad.push((off, case, width, size, p, path.to_svg()));
                    }
                }
            }
        }
        bad.sort_by(|a, b| b.0.total_cmp(&a.0));
        for b in bad.iter().take(12) {
            println!("{b:?}");
        }
        assert!(bad.is_empty(), "{} of {looked} points", bad.len());
    }

    /// At several instants it is the same lines, each what it is alone.
    #[test]
    fn a_stroke_is_the_same_lines_while_it_changes() {
        let mut dice = Dice(0x2545_F491_4F6C_DD1D);
        for case in 0..400 {
            let (join, cap) = pens().nth(case % 9).unwrap();
            let (width, size) = (
                10f64.powf(-0.7 + 2.0 * dice.next()),
                size_of((dice.next() * 256.0) as i32 - 64),
            );
            let path = path(&mut dice, 200.0);
            let pens = [1.0, 1.02, 1.05].map(|k| Stroke::new(width * k).with_join(join).with_caps(cap));
            let all = cut([&path; 3], pens.each_ref(), fine(size), None).unwrap().unwrap();
            assert!(all.iter().all(|l| l.len() == all[0].len()));
            for (pen, lines) in pens.iter().zip(&all) {
                let alone = one(&path, pen, size);
                assert!(alone.len() <= lines.len());
                for _ in 0..60 {
                    let l = lines[(dice.next() * lines.len() as f64) as usize];
                    let p = l[0].lerp(l[1], dice.next());
                    let off = near(&alone, p) * size;
                    assert!(off < 0.02, "{off} px, case {case}: {}", path.to_svg());
                }
            }
        }
    }

    /// Where it is cut into more lines, or fewer, nothing moves.
    #[test]
    fn a_stroke_changes_smoothly_with_its_size() {
        let mut dice = Dice(0xD1B5_4A32_D192_ED03);
        for case in 0..250 {
            let (join, cap) = pens().nth(case % 9).unwrap();
            let width = 10f64.powf(-0.7 + 2.0 * dice.next());
            let pen = Stroke::new(width).with_join(join).with_caps(cap);
            let path = path(&mut dice, 200.0);
            let mut size = 2f64.powf(-3.0 + 3.0 * dice.next());
            let mut last = one(&path, &pen, size);
            for k in 0..40 {
                // By a hair, then on to where it is another number of lines.
                let (by, most) = if k % 2 == 0 {
                    (1.0 + 1e-6, 0.005)
                } else {
                    (size_of(9), 1.5 * CUT)
                };
                size *= by;
                let next = one(&path, &pen, size);
                for _ in 0..40 {
                    let (from, to) = if dice.next() < 0.5 {
                        (&last, &next)
                    } else {
                        (&next, &last)
                    };
                    let l = from[(dice.next() * from.len() as f64) as usize];
                    let off = near(to, l[0].lerp(l[1], dice.next())) * size;
                    assert!(off <= most, "{off} px, case {case}, to size {size}: {}", path.to_svg());
                }
                last = next;
            }
        }
    }

    /// What of a stroke is not near what is seen of it is left out, and what is
    /// seen stays as it is.
    #[test]
    fn a_stroke_is_whole_where_it_is_seen() {
        let mut dice = Dice(0xA076_1D64_78BD_642F);
        let (mut all, mut some) = (0, 0);
        for case in 0..900 {
            let (join, cap) = pens().nth(case % 9).unwrap();
            let width = 10f64.powf(-0.7 + 1.7 * dice.next());
            let size = 2f64.powf(-1.0 + 4.0 * dice.next());
            let pen = Stroke::new(width).with_join(join).with_caps(cap);
            let path = path(&mut dice, 200.0);
            let seen = Rect::from_center_size(dice.point(200.0), (40.0 * dice.next(), 70.0 * dice.next()));
            let whole = one(&path, &pen, size);
            let [part] = cut([&path], [&pen], fine(size), Some(seen)).unwrap().unwrap();
            (all, some) = (all + whole.len(), some + part.len());
            for _ in 0..80 {
                let p = seen.origin() + Vec2::new(seen.width() * dice.next(), seen.height() * dice.next());
                let (a, b) = (winds(&whole, p), winds(&part, p));
                assert_eq!(a, b, "case {case}, {pen:?} in {seen:?} at {p:?}: {}", path.to_svg());
            }
        }
        assert!(some * 3 < all * 2, "{some} of {all} lines");
    }
}
