//! The lines of a hand that is seen close: round what lies on the rest of it, and
//! between two fingers side by side.
//!
//! Which part of the hand is nearest to us is asked for at every point of a grid. A
//! line goes where that changes from one part to another, exactly there, so any pose
//! has its lines from any side and they move as smoothly as the hand does.

use super::{BONES, Cap, Seen, smooth};

/// How wide a line is, mm, where it is as clear (mm) as [`ALL`] or more.
pub(super) const LINE: f64 = 1.8;
const ALL: f64 = 2.0;
/// How many pieces of a line there is room for, and the numbers of each: its corners.
pub(super) const MOST: usize = 160;
pub(super) const EACH: usize = 8;

/// How far apart the points are that are asked, mm.
const GRID: f64 = 2.0;
/// How far one part is over another before its edge has a line, mm.
const OVER: f64 = 2.5;
/// How far the hand goes on beyond a line at least, mm: none runs beside its outline.
const BEYOND: f64 = 3.5;
/// Lines this long (mm) with all they touch don't show yet; three times as long ones
/// show all.
const LEAST: f64 = 4.0;
/// How far behind all else what fills it is, mm.
const DEEP: f64 = 200.0;
/// How far across a pit among the fingers is, mm, to have no lines round it yet, and
/// to have them all: a finger that is curled up has one that would look scribbled on it.
const PIT: [f64; 2] = [17.0, 23.0];
/// The ways it is looked across: straight on, and to both sides of that.
const ACROSS: [[f64; 2]; 5] = [[1.0, 0.0], [0.82, 0.57], [0.82, -0.57], [0.36, 0.93], [0.36, -0.93]];
/// Each point of a line goes between those this many before and after it, once for each,
/// for the line to be round.
const ROUND: [usize; 3] = [1, 2, 3];
/// How long a line's pieces are at most, mm.
const PIECE: f64 = 3.0;
/// Where the thumb is among the fingers, and the palm.
const THUMB: usize = 4;
const PALM: usize = 5;

/// A part of the hand as we see it.
struct Part {
    a: [f64; 3],
    d: [f64; 3],
    /// How long it looks, and 1 through that by itself.
    long: f64,
    per: f64,
    r: f64,
    /// Which finger it is of ([`THUMB`], [`PALM`]), and which of its bones: the one in
    /// the palm is before 0.
    finger: usize,
    bone: i32,
    drawn: bool,
}

impl Part {
    fn of(k: usize, c: &Cap, s: &Seen, drawn: bool) -> Part {
        let (finger, bone) = match k {
            3..=6 => (k - 3, -1),
            10 | 11 => (THUMB, k as i32 - 9),
            12.. => ((k - 12) / 3, ((k - 12) % 3) as i32),
            _ => (PALM, -1),
        };
        // (Where the gap beside a finger is closed it is as wide as what closes it.)
        let closed = match finger {
            0..=3 if bone >= 0 => {
                let beside = [finger.checked_sub(1), Some(finger).filter(|f| *f < 3)];
                beside.into_iter().flatten().map(|f| s.closes[f]).fold(0.0, f64::max) / 2.0
            }
            _ => 0.0,
        };
        let d = [c.b[0] - c.a[0], c.b[1] - c.a[1], c.b[2] - c.a[2]];
        let l2 = d[0] * d[0] + d[1] * d[1];
        Part {
            a: c.a,
            d,
            long: l2.sqrt(),
            per: if l2 > 1e-9 { 1.0 / l2 } else { 0.0 },
            r: c.w / 2.0 + closed,
            finger,
            bone,
            drawn,
        }
    }

    /// Where along it (0..1) `q` is beside it.
    fn along(&self, q: [f64; 2]) -> f64 {
        (((q[0] - self.a[0]) * self.d[0] + (q[1] - self.a[1]) * self.d[1]) * self.per).clamp(0.0, 1.0)
    }

    /// From the place `u` along it to `q`.
    fn from(&self, u: f64, q: [f64; 2]) -> [f64; 2] {
        [q[0] - self.a[0] - self.d[0] * u, q[1] - self.a[1] - self.d[1] * u]
    }

    /// How far within its outline `q` is, mm: below 0 it is outside.
    fn within(&self, q: [f64; 2]) -> f64 {
        let v = self.from(self.along(q), q);
        self.r - (v[0] * v[0] + v[1] * v[1]).sqrt()
    }

    /// From where to where it is at a height, if it is.
    fn row(&self, y: f64) -> Option<[f64; 2]> {
        let mut is = [f64::INFINITY, f64::NEG_INFINITY];
        let mut at = |x: f64| is = [is[0].min(x), is[1].max(x)];
        // Its round ends, and its two sides between them.
        for u in [0.0, 1.0] {
            let (x, off) = (self.a[0] + self.d[0] * u, y - self.a[1] - self.d[1] * u);
            if off.abs() <= self.r {
                let half = (self.r * self.r - off * off).sqrt();
                at(x - half);
                at(x + half);
            }
        }
        if self.d[1].abs() > 1e-9 {
            let out = self.r * self.per.sqrt();
            for side in [-out, out] {
                let u = (y - self.a[1] - self.d[0] * side) / self.d[1];
                if (0.0..=1.0).contains(&u) {
                    at(self.a[0] + self.d[0] * u - self.d[1] * side);
                }
            }
        }
        (is[0] <= is[1]).then_some(is)
    }

    /// How far toward us it is at `q` or that near it, −∞ where it isn't. (The ends of
    /// one that comes toward us are nearer than what is beside `q`.)
    fn top(&self, q: [f64; 2], near: f64) -> f64 {
        let u = self.along(q);
        let v = self.from(u, q);
        let far = v[0] * v[0] + v[1] * v[1];
        if far > (self.r + near) * (self.r + near) {
            return f64::NEG_INFINITY;
        }
        let at = |u: f64, far: f64| self.a[2] + self.d[2] * u + (self.r * self.r - far).max(0.0).sqrt();
        let mut top = at(u, far);
        for end in [0.0, 1.0] {
            let v = self.from(end, q);
            let far = v[0] * v[0] + v[1] * v[1];
            if far <= (self.r + near) * (self.r + near) {
                top = top.max(at(end, far));
            }
        }
        top
    }
}

/// Where a line may cross from one point of the grid to the next.
#[derive(Clone, Copy)]
struct Crossing {
    at: [f64; 2],
    /// How clearly there is a line (mm): it begins at 0, and is thin as long as this is
    /// little, so lines come and go softly.
    clear: f64,
    /// The finger that is over the other, and that.
    fingers: [usize; 2],
}

/// The hand's parts, and which of them is nearest to us at each point of the grid.
struct Grid<'a> {
    s: &'a Seen,
    parts: Vec<Part>,
    from: [f64; 2],
    wide: usize,
    high: usize,
    nearest: Vec<u8>,
    /// How far toward us that is.
    heights: Vec<f64>,
}

const NONE: u8 = u8::MAX;

impl<'a> Grid<'a> {
    fn of(s: &'a Seen, drawn: &[bool; 24]) -> Grid<'a> {
        let mut parts: Vec<Part> = (s.caps.iter().enumerate())
            .map(|(k, c)| Part::of(k, c, s, drawn[k]))
            .collect();
        // (What fills a closed hand is deep inside it, whichever way that is turned.)
        parts.extend(s.inside.iter().filter(|c| c.w > 0.0).map(|c| {
            let mut inside = Part::of(0, c, s, false);
            inside.a[2] -= DEEP;
            inside
        }));
        // (Round its fingers: nothing else has lines.)
        let (mut from, mut to) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for p in parts.iter().filter(|p| p.finger != PALM) {
            for i in 0..2 {
                from[i] = from[i].min(p.a[i].min(p.a[i] + p.d[i]) - p.r - GRID);
                to[i] = to[i].max(p.a[i].max(p.a[i] + p.d[i]) + p.r + GRID);
            }
        }
        let [wide, high] = [0, 1].map(|i| ((to[i] - from[i]) / GRID).ceil() as usize + 1);
        let mut nearest = vec![NONE; wide * high];
        let mut heights = vec![f64::NEG_INFINITY; wide * high];
        // (The points of it from one place to another.)
        let on = |a: f64, b: f64, first: f64, most: usize| {
            let to = |v: f64| ((v - first) / GRID).max(0.0);
            (to(a).ceil() as usize)..(to(b) as usize + 1).min(most)
        };
        for (k, p) in parts.iter().enumerate() {
            let ends = [p.a[1], p.a[1] + p.d[1]];
            for j in on(ends[0].min(ends[1]) - p.r, ends[0].max(ends[1]) + p.r, from[1], high) {
                let y = from[1] + j as f64 * GRID;
                let Some([a, b]) = p.row(y).filter(|r| r[1] >= from[0]) else {
                    continue;
                };
                for i in on(a, b, from[0], wide) {
                    let top = p.top([from[0] + i as f64 * GRID, y], 0.0);
                    let at = j * wide + i;
                    if top > heights[at] {
                        (heights[at], nearest[at]) = (top, k as u8);
                    }
                }
            }
        }
        Grid {
            s,
            parts,
            from,
            wide,
            high,
            nearest,
            heights,
        }
    }

    /// How far across what lies below `level` is from `q`, mm, about the way `out`: as
    /// far as it goes on the farthest, and as far as counts where it goes on to the
    /// hand's outline.
    fn across(&self, q: [f64; 2], out: [f64; 2], level: f64) -> f64 {
        let most = (PIT[1] / GRID).ceil() as usize + 1;
        let mut far: f64 = 0.0;
        for [c, s] in ACROSS {
            let way = [c * out[0] - s * out[1], s * out[0] + c * out[1]];
            let mut before = f64::NEG_INFINITY;
            let mut long = PIT[1];
            for k in 1..=most {
                let [i, j] = [0, 1].map(|i| (q[i] + way[i] * k as f64 * GRID - self.from[i]) / GRID);
                let (i, j) = (i.round(), j.round());
                if i < 0.0 || j < 0.0 || i >= self.wide as f64 || j >= self.high as f64 {
                    break;
                }
                let here = self.heights[j as usize * self.wide + i as usize];
                if here == f64::NEG_INFINITY {
                    break;
                }
                if here > level {
                    let part = if before.is_finite() {
                        (level - before) / (here - before)
                    } else {
                        0.5
                    };
                    long = (k as f64 - 1.0 + part.clamp(0.0, 1.0)) * GRID;
                    break;
                }
                before = here;
            }
            far = far.max(long);
            if far >= PIT[1] {
                break;
            }
        }
        far
    }

    fn at(&self, i: usize, j: usize) -> [f64; 2] {
        [self.from[0] + i as f64 * GRID, self.from[1] + j as f64 * GRID]
    }

    /// Where between two points beside each other one part ends and the other begins.
    fn crossing(&self, p: (usize, usize), q: (usize, usize)) -> Option<Crossing> {
        let (ka, kb) = (self.nearest[p.1 * self.wide + p.0], self.nearest[q.1 * self.wide + q.0]);
        if ka == kb {
            return None;
        }
        let (p, q) = (self.at(p.0, p.1), self.at(q.0, q.1));
        let between = |u: f64| [p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u];
        if ka == NONE || kb == NONE {
            // (The hand's own outline: the lines end at it.)
            return Some(Crossing {
                at: between(0.5),
                clear: f64::NEG_INFINITY,
                fingers: [PALM; 2],
            });
        }
        let (a, b) = (&self.parts[ka as usize], &self.parts[kb as usize]);
        if a.bone.max(b.bone) < 0 && (a.finger.abs_diff(b.finger) != 1 || self.s.roots.iter().all(|r| *r >= 0.0)) {
            // (One palm.)
            return Some(Crossing {
                at: between(0.5),
                clear: f64::NEG_INFINITY,
                fingers: [a.finger, b.finger],
            });
        }
        let (mut u0, mut u1) = (0.0, 1.0);
        for _ in 0..7 {
            let u = (u0 + u1) / 2.0;
            let at = between(u);
            let here = a.top(at, 0.0);
            if here > f64::NEG_INFINITY && here >= b.top(at, 0.0) {
                u0 = u
            } else {
                u1 = u
            }
        }
        let at = between((u0 + u1) / 2.0);
        // (How near each is, at its very edge too, and how far apart they are.)
        let apart = -b.within(at).min(0.0);
        let tops = [a.top(at, 0.1), b.top(at, 0.1 + apart)];
        let over = tops[0] - tops[1];
        let (up, under) = if over >= 0.0 { (a, b) } else { (b, a) };
        let mut clear = self.clear(up, under, over.abs(), at).min(ALL - 4.0 * apart);
        // (Nor round what is seen of the rest between fingers that are curled up.)
        let deep = smooth((over.abs() - OVER) / OVER);
        if clear > -ALL && deep > 0.0 {
            let out = up.from(up.along(at), at);
            let long = out[0].hypot(out[1]).max(1e-6);
            let level = tops[0].max(tops[1]) - 0.4 * over.abs();
            let far = self.across(at, [out[0] / long, out[1] / long], level);
            let shows = 2.0 * ALL * (far - PIT[0]) / (PIT[1] - PIT[0]) - ALL;
            clear = clear.min(ALL + (shows - ALL) * deep);
        }
        Some(Crossing {
            at,
            clear,
            fingers: [up.finger, under.finger],
        })
    }

    /// How clearly there is a line where the edge of `up` is `over` mm over `under`, or
    /// the two lie side by side.
    fn clear(&self, up: &Part, under: &Part, over: f64, q: [f64; 2]) -> f64 {
        let beside = up.finger != under.finger && up.finger.max(under.finger) <= THUMB;
        let line = match beside {
            // Between two fingers from where they part: before it they are one palm.
            true if up.bone.max(under.bone) <= 0 && up.finger.abs_diff(under.finger) == 1 => {
                let at = |p: &Part| match p.bone {
                    0 => p.along(q),
                    _ => (p.along(q) - 1.0) * p.long.max(1.0) / BONES[p.finger][0],
                };
                let from = self.s.roots[up.finger.min(under.finger)];
                ((at(up) + at(under)) / 2.0 - from) * BONES[up.finger][0] / 3.0
            }
            true if up.bone.min(under.bone) >= 0 => ALL,
            _ if up.bone.max(under.bone) < 0 => f64::NEG_INFINITY,
            _ => over - OVER,
        };
        // (A thumb's begins a little way from the palm it comes out of.)
        let line = match (up.finger, up.bone) {
            (THUMB, 1) if under.bone < 0 => line.min((up.along(q) - 0.3) * up.long / 3.0),
            _ => line,
        };
        if line <= -ALL || !up.drawn {
            return -ALL;
        }
        let v = up.from(up.along(q), q);
        let long = v[0].hypot(v[1]).max(1e-6);
        let out = [v[0] / long, v[1] / long];
        // How far the hand goes on round a place beside this one, no more than counts.
        let on = |across: f64, along: f64| {
            let at = [
                q[0] + out[0] * across - out[1] * along,
                q[1] + out[1] * across + out[0] * along,
            ];
            let mut most = under.within(at);
            for p in &self.parts {
                if most >= ALL {
                    break;
                }
                most = most.max(p.within(at));
            }
            most
        };
        // (Nor over it, at its end.)
        line.min(on(BEYOND, 0.0)).min(on(0.0, LINE)).min(on(0.0, -LINE))
    }
}

/// Every place a line may cross the grid, and what is between them.
#[derive(Default)]
struct Net {
    crossings: Vec<Crossing>,
    /// The two pieces that meet at each: one where it ends.
    meet: Vec<[Option<usize>; 2]>,
    /// The two crossings each piece is between.
    pieces: Vec<[usize; 2]>,
    /// Another one each touches, or itself: from there to there to the same one for all
    /// that touch each other.
    touch: Vec<usize>,
}

impl Net {
    fn add(&mut self, c: Crossing) -> usize {
        self.crossings.push(c);
        self.meet.push([None; 2]);
        self.touch.push(self.touch.len());
        self.crossings.len() - 1
    }

    /// The one all that touches `c` comes to.
    fn first(&self, mut c: usize) -> usize {
        while self.touch[c] != c {
            c = self.touch[c];
        }
        c
    }

    fn join(&mut self, a: usize, b: usize) {
        // (Two that are hidden have nothing between them.)
        if self.hidden(a) && self.hidden(b) {
            return;
        }
        for c in [a, b] {
            let free = usize::from(self.meet[c][0].is_some());
            self.meet[c][free] = Some(self.pieces.len());
        }
        self.pieces.push([a, b]);
    }

    /// Whether nothing shows at a crossing, whatever is beside it.
    fn hidden(&self, c: usize) -> bool {
        self.crossings[c].clear <= -ALL
    }

    /// The crossings on the sides of one cell of the grid as lines through it.
    fn cell(&mut self, here: &mut [usize]) {
        // Two of them are one line, those of one finger that are the clearest. What else
        // there is ends in the middle of it.
        here.sort_by(|a, b| self.crossings[*b].clear.total_cmp(&self.crossings[*a].clear));
        let [a, b, ..] = here[..] else { return };
        if self.hidden(a) {
            return;
        }
        let alike = {
            let (a, b) = (self.crossings[a].fingers, self.crossings[b].fingers);
            a[0] == b[0] || a == [b[1], b[0]]
        };
        let through = if here.len() == 2 || alike { 2 } else { 0 };
        // (Of those that show, else.)
        let of = match through {
            2 => 2,
            _ => here.iter().take_while(|c| !self.hidden(**c)).count(),
        };
        let mid = [0, 1].map(|i| here[..of].iter().map(|c| self.crossings[*c].at[i]).sum::<f64>() / of as f64);
        if through == 2 {
            self.join(a, b);
        }
        let mut shown: Option<usize> = None;
        let mut touch = |net: &mut Net, c: usize| {
            // (Only what shows does.)
            if net.crossings[c].clear > 0.0
                && let Some(was) = shown.replace(c)
            {
                let (a, b) = (net.first(was), net.first(c));
                net.touch[a] = b;
            }
        };
        for (k, c) in here.iter().enumerate() {
            touch(self, *c);
            if k >= through && !self.hidden(*c) {
                let end = self.add(Crossing {
                    at: mid,
                    ..self.crossings[*c]
                });
                self.join(*c, end);
                touch(self, end);
            }
        }
    }

    /// The pieces that go on from one another, each line its crossings.
    fn lines(&self) -> Vec<Vec<usize>> {
        let mut done = vec![false; self.pieces.len()];
        let mut out = Vec::new();
        // From their ends first, then those that go round.
        for open in [true, false] {
            for first in 0..self.pieces.len() {
                let end = self.pieces[first].into_iter().find(|c| self.meet[*c][1].is_none());
                let start = end.or((!open).then_some(self.pieces[first][0]));
                let Some(mut at) = start.filter(|_| !done[first]) else {
                    continue;
                };
                let mut line = vec![at];
                let mut next = Some(first);
                while let Some(piece) = next {
                    done[piece] = true;
                    let [a, b] = self.pieces[piece];
                    at = if a == at { b } else { a };
                    line.push(at);
                    next = self.meet[at].into_iter().flatten().find(|p| !done[*p]);
                }
                out.push(line);
            }
        }
        out
    }
}

/// The lines, mm as `s`: the corners of their `MOST` pieces, all 0 of what there isn't.
pub(super) fn lines(s: &Seen, drawn: &[bool; 24]) -> Vec<[[f64; 2]; EACH / 2]> {
    cut(&net(&Grid::of(s, drawn)))
}

/// Where the parts of the hand meet.
fn net(g: &Grid) -> Net {
    let mut net = Net::default();
    // (What crosses each side of its cells, by the point it goes right or down from.)
    const NOT_YET: u32 = u32::MAX;
    let mut known = vec![NOT_YET; 2 * g.wide * g.high];
    for j in 0..g.high.saturating_sub(1) {
        for i in 0..g.wide.saturating_sub(1) {
            let row = |j: usize| &g.nearest[j * g.wide + i..j * g.wide + i + 2];
            let (over, below) = (row(j), row(j + 1));
            if over[0] == over[1] && over == below {
                continue;
            }
            let sides = [
                ((i, j), (i + 1, j), 0),
                ((i + 1, j), (i + 1, j + 1), 1),
                ((i, j + 1), (i + 1, j + 1), 0),
                ((i, j), (i, j + 1), 1),
            ];
            let (mut here, mut n) = ([0; 4], 0);
            for (p, q, way) in sides {
                let known = &mut known[2 * (p.1 * g.wide + p.0) + way];
                if *known == NOT_YET {
                    let Some(c) = g.crossing(p, q) else { continue };
                    *known = net.add(c) as u32;
                }
                here[n] = *known as usize;
                n += 1;
            }
            net.cell(&mut here[..n]);
        }
    }
    net
}

/// A point of a line, how clear that is there and how far along it.
type Point = ([f64; 2], f64, f64);

/// The same line as a hand draws it: round where its parts meet at a corner. It begins
/// and ends where it did, and what goes round goes on doing so.
fn rounded(line: &mut [Point]) {
    let last = line.len() - 1;
    let whole = last > 2 && line[0].0 == line[last].0;
    let mut was: Vec<[f64; 2]> = line.iter().map(|p| p.0).collect();
    let mut now = was.clone();
    for far in ROUND.into_iter().filter(|far| *far <= last) {
        // (Beyond an end it goes on as it came there, turned round, so the end stays.)
        let at = |k: isize| match (k, last as isize) {
            (k, last) if whole => was[k.rem_euclid(last) as usize],
            (k, _) if k < 0 => [0, 1].map(|i| 2.0 * was[0][i] - was[-k as usize][i]),
            (k, last) if k > last => [0, 1].map(|i| 2.0 * was[last as usize][i] - was[(2 * last - k) as usize][i]),
            (k, _) => was[k as usize],
        };
        for (k, now) in now.iter_mut().enumerate() {
            let [a, b, c] = [-1, 0, 1].map(|side| at(k as isize + side * far as isize));
            *now = [0, 1].map(|i| 0.25 * (a[i] + c[i]) + 0.5 * b[i]);
        }
        std::mem::swap(&mut was, &mut now);
    }
    let mut far = 0.0;
    for (k, p) in line.iter_mut().enumerate() {
        if k > 0 {
            far += (was[k][0] - was[k - 1][0]).hypot(was[k][1] - was[k - 1][1]);
        }
        (p.0, p.2) = (was[k], far);
    }
}

/// What shows of them, cut into pieces.
fn cut(net: &Net) -> Vec<[[f64; 2]; EACH / 2]> {
    // (With what it touches of the others.)
    let mut shown: Vec<(Vec<Point>, usize)> = Vec::new();
    for line in net.lines() {
        let whole = |k: usize| net.first(line[k]);
        let line: Vec<Crossing> = line.iter().map(|c| net.crossings[*c]).collect();
        // (One that is hidden by itself between two that aren't hardly is.)
        let near = |k: usize| line[k].clear.clamp(-ALL, ALL);
        let clear = |k: usize| (near(k.saturating_sub(1)) + 2.0 * near(k) + near((k + 1).min(line.len() - 1))) / 4.0;
        let mut now: Vec<Point> = Vec::new();
        let add = |now: &mut Vec<Point>, at: [f64; 2], clear: f64| {
            let far = now
                .last()
                .map_or(0.0, |(p, _, far)| far + (at[0] - p[0]).hypot(at[1] - p[1]));
            now.push((at, clear, far));
        };
        for k in 1..line.len() {
            let (a, b) = (clear(k - 1), clear(k));
            let (p, q) = (line[k - 1].at, line[k].at);
            if a <= 0.0 && b <= 0.0 {
                continue;
            }
            // (Where it begins or ends between the two.)
            let u = a / (a - b);
            let end = [p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u];
            if now.is_empty() {
                let (at, clear) = if a > 0.0 { (p, a) } else { (end, 0.0) };
                add(&mut now, at, clear);
            }
            let (at, clear) = if b > 0.0 { (q, b) } else { (end, 0.0) };
            add(&mut now, at, clear);
            if b <= 0.0 {
                shown.push((std::mem::take(&mut now), whole(k - 1)));
            }
        }
        shown.extend(Some(now).filter(|l| l.len() > 1).map(|l| (l, whole(line.len() - 1))));
    }
    shown.iter_mut().for_each(|(l, _)| rounded(l));
    let long = |l: &[Point]| l[l.len() - 1].2;
    let mut touching = vec![0.0; net.touch.len()];
    shown.iter().for_each(|(l, whole)| touching[*whole] += long(l));
    shown.retain(|(l, whole)| touching[*whole] > LEAST && long(l) > 0.0);
    let all: f64 = shown.iter().map(|(l, _)| long(l)).sum();
    let piece = PIECE.max(all / MOST.saturating_sub(shown.len()).max(1) as f64);
    let mut out = Vec::with_capacity(MOST);
    for (line, whole) in &shown {
        let long = long(line);
        let wide = LINE / 2.0 * smooth((touching[*whole] - LEAST) / (2.0 * LEAST));
        let n = (long / piece).ceil() as usize;
        let mut k = 1;
        let points: Vec<([f64; 2], f64)> = (0..=n)
            .map(|j| {
                let to = long * j as f64 / n as f64;
                while k + 1 < line.len() && line[k].2 < to {
                    k += 1;
                }
                let (a, b) = (line[k - 1], line[k]);
                let u = ((to - a.2) / (b.2 - a.2).max(1e-9)).clamp(0.0, 1.0);
                let at = [0, 1].map(|i| a.0[i] + (b.0[i] - a.0[i]) * u);
                (at, wide * smooth((a.1 + (b.1 - a.1) * u) / ALL))
            })
            .collect();
        // Its two sides at each point.
        let sides: Vec<[[f64; 2]; 2]> = (0..=n)
            .map(|j| {
                let (a, b) = (points[j.saturating_sub(1)].0, points[(j + 1).min(n)].0);
                let (x, y) = (b[0] - a[0], b[1] - a[1]);
                let (at, half) = points[j];
                let half = half / x.hypot(y).max(1e-6);
                [1.0, -1.0].map(|s| [at[0] - s * y * half, at[1] + s * x * half])
            })
            .collect();
        out.extend(sides.windows(2).map(|w| [w[0][0], w[1][0], w[1][1], w[0][1]]));
    }
    out.resize(MOST, [[0.0; 2]; EACH / 2]);
    out
}
