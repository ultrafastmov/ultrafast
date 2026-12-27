//! Outlines cut into lines, as the GPU takes them.
//!
//! Outlines are cut in their own space: one without curves once, one with
//! curves fine enough for the size it is drawn at, in small steps ([`level`])
//! between which nothing shows. So a shape that moves or turns, or zooms a
//! little, is the same lines under another matrix, and its picture does not
//! depend on which frames were drawn before.

use crate::geom;
use crate::ops::{self, Affine};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// Lines one threadgroup of `canvas_lines` takes.
pub(super) const BLOCK: usize = 64;

/// An outline's lines, ready for the GPU.
#[derive(Debug)]
pub(super) struct Cut {
    pub id: u64,
    pub lines: geom::Lines,
    /// Per block of lines: the sum of their |dx| + |dy|, and how many runs of
    /// lines one after another it has.
    pub reach: Vec<f32>,
    pub runs: Vec<u32>,
    /// Per block of lines, where they are, if they are kept exactly.
    boxes: Vec<[f64; 4]>,
    /// Per block of lines, their bounds about the middle.
    pub blocks: Vec<[f32; 4]>,
    /// The area of its contours (each on its own, holes added), in its own space.
    area: f64,
    /// See [`Cut::size`].
    length: OnceLock<f64>,
    /// It winds the other way: its signed area is less than none.
    pub turned: bool,
    /// Its outline never changes: later frames draw it, too.
    pub still: bool,
}

impl Cut {
    pub fn new(lines: geom::Lines, still: bool) -> Arc<Cut> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let reach = lines
            .lines
            .chunks(BLOCK)
            .map(|b| b.iter().map(|l| (l[2] - l[0]).abs() + (l[3] - l[1]).abs()).sum())
            .collect();
        let runs = lines
            .lines
            .chunks(BLOCK)
            .map(|b| {
                1 + b
                    .windows(2)
                    .filter(|l| [l[0][2], l[0][3]] != [l[1][0], l[1][1]])
                    .count() as u32
            })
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
        let (area, turned) = measure(&lines);
        Arc::new(Cut {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            lines,
            reach,
            runs,
            boxes,
            blocks,
            area,
            length: OnceLock::new(),
            turned,
            still,
        })
    }

    /// The area of its contours (each on its own, holes added) and the length of
    /// its outline, in its own space.
    pub fn size(&self) -> [f64; 2] {
        let long = |s: &[f32; 4]| {
            let [x0, y0, x1, y1] = s.map(|v| v as f64);
            (x1 - x0).hypot(y1 - y0)
        };
        let length = || self.lines.lines.iter().map(long).fold(0.0, |all, l| all + l);
        [self.area, *self.length.get_or_init(length)]
    }
}

/// The area of an outline (each contour's, holes added), and whether its signed
/// area is less than none.
fn measure(l: &geom::Lines) -> (f64, bool) {
    let (mut area, mut signed, mut contour) = (0.0f64, 0.0f64, 0.0f64);
    let mut last: Option<[f32; 2]> = None;
    for s in &l.lines {
        if last != Some([s[0], s[1]]) {
            area += contour.abs() / 2.0;
            contour = 0.0;
        }
        let [x0, y0, x1, y1] = s.map(|v| v as f64);
        let cross = x0 * y1 - x1 * y0;
        contour += cross;
        signed += cross;
        last = Some([s[2], s[3]]);
    }
    (area + contour.abs() / 2.0, signed < 0.0)
}

/// How far (in its own space) the corners of an outline go while it is `a`,
/// then `m`, then `b`, and how far those of `m` are from halfway between the
/// others' at most; none when they are not made of the same lines.
pub(super) fn goes(a: &Cut, m: &Cut, b: &Cut) -> Option<[f64; 2]> {
    let (p, q, r) = (&a.lines, &m.lines, &b.lines);
    let n = q.lines.len();
    let same = n > 0 && p.lines.len() == n && r.lines.len() == n;
    let exact = [p, q, r].iter().any(|l| !l.exact.is_empty());
    if !same || exact || a.turned != m.turned || b.turned != m.turned {
        return None;
    }
    let from = |l: &geom::Lines| [0, 1].map(|k| (l.middle[k] - q.middle[k]) as f32);
    let ([ax, ay], [bx, by]) = (from(p), from(r));
    let (mut far, mut off) = (0.0f32, 0.0f32);
    let long = |x: f32, y: f32| x * x + y * y;
    for ((s, e), t) in p.lines.iter().zip(&q.lines).zip(&r.lines) {
        for k in [0, 2] {
            let (x0, y0) = (s[k] + ax - e[k], s[k + 1] + ay - e[k + 1]);
            let (x1, y1) = (t[k] + bx - e[k], t[k + 1] + by - e[k + 1]);
            far = far.max(long(x0, y0)).max(long(x1, y1)).max(long(x1 - x0, y1 - y0));
            off = off.max(long(x0 + x1, y0 + y1));
        }
    }
    (far.is_finite() && off.is_finite()).then(|| [far.sqrt() as f64, off.sqrt() as f64 / 2.0])
}

/// The outline a part `w` of the way from `a` to `b`, which are made of the
/// same lines.
pub(super) fn between(a: &Cut, b: &Cut, w: f64) -> Arc<Cut> {
    let (p, q) = (&a.lines, &b.lines);
    let mix = |x: [f64; 2], y: [f64; 2]| [0, 1].map(|k| x[k] + (y[k] - x[k]) * w);
    let part = w as f32;
    let line = |(x, y): (&[f32; 4], &[f32; 4])| std::array::from_fn(|k| x[k] + (y[k] - x[k]) * part);
    let lines = geom::Lines {
        middle: mix(p.middle, q.middle),
        half: mix(p.half, q.half),
        lines: p.lines.iter().zip(&q.lines).map(line).collect(),
        straight: p.straight && q.straight,
        exact: Vec::new(),
        top: p.top.min(q.top),
        reach: p.reach.max(q.reach),
    };
    Cut::new(lines, false)
}

/// Which lines an outline drawn at `stretch` device texels per unit is cut
/// into: those of the step of sizes it is in. (Pure in the stretch, and
/// nothing to be seen between two steps.)
pub(super) fn level(stretch: f64) -> i32 {
    geom::size_step(stretch)
}

pub(super) fn level_scale(level: i32) -> f64 {
    geom::size_of(level)
}

/// How far out of the picture (texels) a shape may go to be drawn as it is:
/// beyond, what the GPU's numbers leave out would show. The lines of larger
/// ones are cut off [`MARGIN`] texels outside the picture.
pub(super) const FAR: f64 = (1u32 << 17) as f64;
pub(super) const MARGIN: f64 = 64.0;

/// How large (texels, its width and height together) an outline is when its
/// lines are kept exactly for that: whatever goes [`FAR`] out of the picture
/// and is seen in it is that large. (A level stands for sizes within a
/// hundredth of it.)
pub(super) const EXACT: f64 = FAR * 0.95;

/// A part of an outline's own space: the squares of a grid that hold what is seen
/// of it. (So as a camera goes on it is the same part for a while.)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Patch {
    /// How large a square is: a power of two.
    side: i32,
    /// Where they start each way, and where they end.
    from: [i64; 2],
    to: [i64; 2],
}

impl Patch {
    /// So many squares are across what is seen, at the most.
    const ACROSS: f64 = 8.0;

    /// That which holds `b`; none when it is no part of anything.
    pub fn of(b: ops::Rect) -> Option<Patch> {
        let long = (b[2] - b[0]).max(b[3] - b[1]);
        if !(long > 0.0 && b.iter().all(|v| v.abs() < long * 1e12)) {
            return None;
        }
        let side = (long / Patch::ACROSS).log2().ceil() as i32;
        let on = b.map(|v| v / 2f64.powi(side));
        Some(Patch {
            side,
            from: [on[0].floor() as i64, on[1].floor() as i64],
            to: [on[2].ceil() as i64, on[3].ceil() as i64],
        })
    }

    pub fn rect(&self) -> kurbo::Rect {
        let at = |v: i64| v as f64 * 2f64.powi(self.side);
        kurbo::Rect::new(at(self.from[0]), at(self.from[1]), at(self.to[0]), at(self.to[1]))
    }

    /// Whether all of `b` is in it.
    pub fn holds(&self, b: ops::Rect) -> bool {
        let r = self.rect();
        r.x0 <= b[0] && r.y0 <= b[1] && r.x1 >= b[2] && r.y1 >= b[3]
    }
}

/// No bounds yet.
pub(super) const NOWHERE: [f64; 4] = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];

/// The bounds of an outline under `m` (no smaller than it is).
pub(super) fn bounds_of(cut: &Cut, m: &Affine) -> [f64; 4] {
    around(cut.lines.middle, cut.lines.half, m)
}

/// The bounds of a box under `m`: its middle, half its size.
pub(super) fn around([mx, my]: [f64; 2], [hx, hy]: [f64; 2], m: &Affine) -> [f64; 4] {
    let [a, b, c, d, e, f] = m.0;
    let (x, y) = (a * mx + c * my + e, b * mx + d * my + f);
    let (rx, ry) = (a.abs() * hx + c.abs() * hy, b.abs() * hx + d.abs() * hy);
    [x - rx, y - ry, x + rx, y + ry]
}

/// The bounds of an outline under `m`, exactly.
pub(super) fn tight(cut: &Cut, m: &Affine) -> [f64; 4] {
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
/// `margin`: how far outside the picture they are still looked at.
pub(super) fn near(cut: &Cut, m: &Affine, origin: [i64; 2], size: [u32; 2], margin: f64) -> Arc<Cut> {
    let margin = MARGIN.max(margin + MARGIN);
    let lo = origin.map(|o| o as f64 - margin);
    let hi = [0, 1].map(|k| origin[k] as f64 + size[k] as f64 + margin);
    let middle = [0, 1].map(|k| (lo[k] + hi[k]) / 2.0);
    let left = (lo[0] - middle[0]) as f32;
    let mut lines: Vec<[f32; 4]> = Vec::new();
    let mut put = |a: (f64, f64), b: (f64, f64)| {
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
    // (None of it is where it counts: all it has on the left goes down as far as
    // up.)
    let all = bounds_of(cut, m);
    let apart = all[0] > hi[0] || all[1] > hi[1] || all[2] < lo[0] || all[3] < lo[1];
    let seen = |block: usize| {
        let b = match cut.boxes.get(block) {
            Some(b) => *b,
            None => {
                let [x0, y0, x1, y1] = cut.blocks[block].map(f64::from);
                [mx + x0, my + y0, mx + x1, my + y1]
            }
        };
        let mid = |i: usize| (b[i] + b[i + 2]) / 2.0;
        let half = |i: usize| (b[i + 2] - b[i]) / 2.0;
        let r = around([mid(0), mid(1)], [half(0), half(1)], m);
        // (A little more: these are sums of large numbers.)
        let more = 1.0 + 1e-9 * r.iter().fold(0.0, |a: f64, v| a.max(v.abs()));
        r[1] <= hi[1] + more && r[3] >= lo[1] - more && r[0] <= hi[0] + more
    };
    // (Many at once are nowhere near it.)
    let blocks = (0..cut.blocks.len()).filter(|b| !apart && seen(*b));
    let some = blocks.flat_map(|b| (b * BLOCK..).zip(cut.lines.lines[b * BLOCK..].iter().take(BLOCK)));
    for (k, l) in some {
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
    let here = geom::Lines {
        middle,
        half,
        lines,
        straight: true,
        exact: Vec::new(),
        top: i32::MAX,
        reach: lo.iter().chain(&hi).fold(0.0, |r: f64, v| r.max(v.abs())),
    };
    Cut::new(here, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cut(d: &str) -> Arc<Cut> {
        let path = kurbo::BezPath::from_svg(d).unwrap();
        Cut::new(geom::cut(&path, 1.0, geom::MOST_EVER, EXACT, None), false)
    }

    /// Where its lines are.
    fn corners(c: &Cut) -> Vec<[f64; 4]> {
        let [x, y] = c.lines.middle;
        let at = |l: &[f32; 4]| [x + l[0] as f64, y + l[1] as f64, x + l[2] as f64, y + l[3] as f64];
        c.lines.lines.iter().map(at).collect()
    }

    /// How often lines (where `corners` has them) go around a point.
    fn winds(lines: &[[f64; 4]], [x, y]: [f64; 2]) -> i32 {
        lines
            .iter()
            .filter(|[x0, y0, x1, y1]| (*y0 <= y) != (*y1 <= y) && x0 + (y - y0) / (y1 - y0) * (x1 - x0) < x)
            .map(|[_, y0, _, y1]| if y1 > y0 { 1 } else { -1 })
            .sum()
    }

    /// The lines of an outline near a picture fill it as all of them do, wherever
    /// it is and however many of them are passed over at once.
    #[test]
    fn the_lines_near_a_picture_fill_it_as_all_do() {
        // Rings and a star, of several thousand lines, kept as they are drawn
        // smaller and exactly, and one that is a part of the way to another.
        let ring = |r: f64, n: usize, wave: f64| {
            let at = |k: usize| {
                let a = std::f64::consts::TAU * k as f64 / n as f64;
                let r = r * (1.0 + wave * (9.0 * a).sin());
                format!("{:.4} {:.4}", r * a.cos(), r * a.sin())
            };
            let all: Vec<String> = (0..n).map(at).collect();
            format!("M{}Z", all.join("L"))
        };
        let d = [ring(400.0, 3000, 0.3), ring(220.0, 1500, 0.0), ring(90.0, 700, 0.5)].concat();
        let path = kurbo::BezPath::from_svg(&d).unwrap();
        let small = Cut::new(geom::cut(&path, 1.0, geom::MOST_EVER, EXACT, None), false);
        let exact = Cut::new(geom::cut(&path, 1000.0, geom::MOST_EVER, EXACT, None), false);
        assert!(small.boxes.is_empty() && !exact.boxes.is_empty());
        let (origin, size) = ([-20i64, 10], [320u32, 180]);
        let (mut seen, mut nothing) = (0, 0);
        for cut in [&small, &exact, &between(&small, &small, 0.4)] {
            for scale in [0.4, 3.0, 40.0, 900.0] {
                for k in 0..60 {
                    // Somewhere on it, or far from it, at the picture's middle.
                    let a = k as f64 * 0.71;
                    let from = [0.0, 88.0, 219.0, 230.0, 390.0, 900.0][k % 6];
                    let turn = Affine::rotate(k as f64 * 13.0).mul(Affine::scale(scale, scale * 0.8));
                    let (x, y) = turn.apply(from * a.cos(), from * a.sin());
                    let m = Affine::translate(140.0 - x, 100.0 - y).mul(turn);
                    let put = |l: &[f64; 4]| {
                        let ((x0, y0), (x1, y1)) = (m.apply(l[0], l[1]), m.apply(l[2], l[3]));
                        [x0, y0, x1, y1]
                    };
                    let all: Vec<[f64; 4]> = corners(cut).iter().map(put).collect();
                    let some = near(cut, &m, origin, size, 0.0);
                    let few = corners(&some);
                    for p in 0..40 {
                        let p = [
                            origin[0] as f64 + (p * 37 % 320) as f64 + 0.37,
                            origin[1] as f64 + (p * 71 % 180) as f64 + 0.61,
                        ];
                        assert_eq!(winds(&few, p), winds(&all, p), "at {p:?}, {scale} times, {k}");
                    }
                    let b = bounds_of(cut, &m);
                    let apart = b[0] > 400.0 || b[2] < -100.0 || b[1] > 300.0 || b[3] < -100.0;
                    assert!(!apart || few.is_empty(), "{} lines of nothing", few.len());
                    nothing += usize::from(apart);
                    seen += usize::from(!few.is_empty());
                }
            }
        }
        assert!(seen > 200 && nothing > 40, "{seen} seen, {nothing} not");
    }

    #[test]
    fn what_goes_straight_is_found_between_its_ends() {
        let (a, b) = (cut("M0 0L10 0L10 10L0 10Z"), cut("M2 0L14 0L14 10L2 10Z"));
        let m = cut("M1 0L12 0L12 10L1 10Z");
        let [far, off] = goes(&a, &m, &b).unwrap();
        assert!((far - 4.0).abs() < 1e-5 && off < 1e-5, "{far} {off}");
        for (p, q) in corners(&between(&a, &b, 0.5)).iter().zip(corners(&m)) {
            assert!(p.iter().zip(&q).all(|(p, q)| (p - q).abs() < 1e-5), "{p:?} {q:?}");
        }
        // A corner half a px off.
        let [_, off] = goes(&a, &cut("M1 0L12 0L12 10.5L1 10Z"), &b).unwrap();
        assert!((off - 0.5).abs() < 1e-5, "{off}");
    }

    #[test]
    fn what_is_made_of_other_lines_goes_nowhere_straight() {
        let (a, b) = (cut("M0 0L10 0L10 10L0 10Z"), cut("M2 0L14 0L14 10L2 10Z"));
        assert!(goes(&a, &cut("M1 0L12 0L12 10L6 12L1 10Z"), &b).is_none());
        // The same number, wound the other way.
        assert!(goes(&a, &cut("M1 0L1 10L12 10L12 0Z"), &b).is_none());
        assert!(goes(&a, &cut("M1 0"), &b).is_none());
    }
}
