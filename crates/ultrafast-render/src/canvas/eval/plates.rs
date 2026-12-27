//! Which layers of a canvas are drawn once for all samples of a frame
//! ([`Plate`]): a camera that goes past a room takes its walls, what hangs on
//! them and all who stand before them along, a thousand layers in three or four
//! runs of them that each go as one. To draw such a run once and put it where it
//! is at each sample is far less work than to draw it there again.
//!
//! How much less is estimated from how many layers there are to go through in
//! each part of the picture. It is a function of the frame alone, so each frame
//! looks the same whoever draws it.

use super::*;

/// How much there is to do is counted in layers of a tile that a sample goes
/// through. So many of them take as long as it does to draw a plate at all, and
/// so many as to read one that goes, a tile of it.
const PASSES: f64 = 250_000.0;
const READ: f64 = 2.5;
/// A canvas has at most so many, so many times as large as what is drawn of it
/// together.
const MOST: usize = 8;
const ROOM: f64 = 10.0;
/// The parts of the picture this looks at: their sides (texels) at least, and how
/// many of them there are across or down at most.
const SIDE: f64 = 256.0;
const ACROSS: f64 = 24.0;

/// Not in a scope ([`Finder::within`]).
const OUTSIDE: u32 = NONE - 1;

/// The picture in parts, and what moves in each.
struct Cells {
    of: ops::Rect,
    side: f64,
    across: usize,
    /// How many times what moves there is drawn, and the lowest and the highest
    /// layer that does.
    cells: Vec<(usize, usize, usize)>,
}

impl Cells {
    fn new(of: ops::Rect) -> Cells {
        let (w, h) = (of[2] - of[0], of[3] - of[1]);
        let side = SIDE.max(w.max(h) / ACROSS);
        let (across, down) = ((w / side).ceil() as usize, (h / side).ceil() as usize);
        Cells {
            of,
            side,
            across,
            cells: vec![(1, usize::MAX, 0); across * down],
        }
    }

    /// Those that `b` touches, and how many tiles of each it has.
    fn under(&self, b: ops::Rect) -> impl Iterator<Item = (usize, f64)> + use<'_> {
        let b = intersect(b, self.of).map(|v| if v.is_finite() { v } else { 0.0 });
        let part = move |k: usize| {
            let (from, to) = (b[k] - self.of[k], b[k + 2] - self.of[k]);
            let all = if from < to {
                (from / self.side) as usize..(to / self.side).ceil() as usize
            } else {
                0..0
            };
            all.map(move |i| {
                let at = i as f64 * self.side;
                (i, (to.min(at + self.side) - from.max(at)).max(0.0))
            })
        };
        const TILE: f64 = (paint::TILE * paint::TILE) as f64;
        part(1).flat_map(move |(y, h)| part(0).map(move |(x, w)| (y * self.across + x, w * h / TILE)))
    }
}

/// Layers that follow one another.
#[derive(Debug, Clone)]
struct Run {
    things: Range<usize>,
    goes: Option<Goes>,
}

struct Finder<'a> {
    look: &'a Look,
    cells: Cells,
    /// Per thing: how it goes, where it is at the frame's time (all of it, and as
    /// much as may show), whether it is drawn the same at every sample, and how
    /// much less there is to do if it were drawn once.
    goes: Vec<Motion>,
    all: Vec<ops::Rect>,
    near: Vec<ops::Rect>,
    held: Vec<bool>,
    saved: Vec<f64>,
    /// Per limb: its first thing, and the one past its last.
    limbs: Vec<(usize, usize)>,
    /// What it takes to draw one at all, and to read one that goes.
    costs: (f64, f64),
    found: Vec<(f64, Plate)>,
}

impl Look {
    /// The innermost scope both are in.
    pub(super) fn both(&self, a: u32, b: u32) -> u32 {
        let up = |s: u32| std::iter::successors(Some(s), |&s| (s != 0).then(|| self.scopes[s as usize].parent));
        let of: Vec<u32> = up(a).collect();
        up(b).find(|s| of.contains(s)).unwrap_or(0)
    }

    /// The layers that are drawn once, for `samples` samples of the part `area`
    /// of it (texels). `of`: how each of its pictures goes. `always`: where that
    /// saves little, too.
    pub fn plates(
        &self,
        of: &dyn Fn(usize) -> Motion,
        area: ops::Rect,
        samples: usize,
        always: bool,
    ) -> Result<Vec<Plate>, RenderError> {
        let n = self.things.len();
        if samples < 2 || !self.moves() {
            return Ok(Vec::new());
        }
        let mut f = Finder {
            look: self,
            cells: Cells::new(intersect(area, self.seen.on)),
            goes: Vec::with_capacity(n),
            all: Vec::with_capacity(n),
            near: Vec::with_capacity(n),
            held: Vec::with_capacity(n),
            saved: vec![0.0; n],
            limbs: vec![(usize::MAX, 0); self.limbs.len()],
            costs: if always { (0.0, 0.0) } else { (PASSES, READ) },
            found: Vec::new(),
        };
        if f.cells.cells.is_empty() {
            return Ok(Vec::new());
        }
        let more = [self.travel + 2.0; 2];
        let mut movers: Vec<(usize, usize, ops::Rect)> = Vec::new();
        let mut abouts: Vec<ops::Rect> = Vec::with_capacity(n);
        for (i, x) in self.things.iter().enumerate() {
            let at = self.boxes(x);
            // (Where it is at any time counts for what there is to do.)
            let about = at.or_else(|| x.cut.as_ref().map(|c| [0, 1, 2].map(|k| boxed(x, c, 0.0, k))));
            let during = about.map_or(area, |b| b.into_iter().fold(ops::EMPTY, ops::union));
            let all = at.map_or([-1e9, -1e9, 1e9, 1e9], |b| b[1]);
            f.all.push(all);
            f.near.push(self.seen.near(all, more).unwrap_or(all));
            // (A picture that is moved, or another at each sample, is not the
            // same wherever it is put.)
            let same = (self.shows(x)).is_none_or(|k| matches!(of(k as usize), Motion::Any | Motion::Still));
            f.held.push(same && !x.flashes && !x.morphs && (!x.each || !x.goes));
            f.goes.push(match x.flashes || x.goes && self.sparse(x) {
                true => Motion::Own,
                false => self.goes_as(x, &|k| (of(k), area))?,
            });
            if let Some(l) = f.limbs.get_mut(x.limb as usize) {
                *l = (l.0.min(i), l.1.max(i + 1));
            }
            let stops = if x.gone { 1 } else { self.stops(x, samples)? };
            if stops > 1 {
                movers.push((i, stops, during));
            }
            abouts.push(self.seen.near(during, more).unwrap_or([0.0; 4]));
        }
        // (In a part of the picture, what is drawn at each sample is all from the
        // lowest layer that moves to the highest: whole scopes, of those in the
        // one that holds all that moves.)
        let Some(all) = movers
            .iter()
            .map(|m| self.things[m.0].scope)
            .reduce(|a, b| self.both(a, b))
        else {
            return Ok(Vec::new());
        };
        let tops: Vec<u32> = self.things.iter().map(|x| f.within(x.scope, all)).collect();
        let mut whole: Vec<Range<usize>> = Vec::with_capacity(n);
        for i in 0..n {
            let same = |k: usize| tops[k] == tops[i] && !matches!(tops[i], NONE | OUTSIDE);
            let r = match whole.last() {
                Some(r) if i > 0 && r.contains(&i) => r.clone(),
                _ => i..(i + 1..n).find(|&k| !same(k)).unwrap_or(n).max(i + 1),
            };
            let r = if same(i) { r } else { i..i + 1 };
            whole.push(r);
        }
        for (i, stops, during) in movers {
            let cells: Vec<usize> = f.cells.under(during).map(|(c, _)| c).collect();
            for c in cells {
                let (most, first, last) = &mut f.cells.cells[c];
                (*most, *first, *last) = (
                    (*most).max(stops),
                    (*first).min(whole[i].start),
                    (*last).max(whole[i].end - 1),
                );
            }
        }
        for i in (0..n).filter(|&i| !self.things[i].gone) {
            f.saved[i] = f
                .cells
                .under(abouts[i])
                .map(|(c, tiles)| (f.cells.times(c, i, i) - 1) as f64 * tiles)
                .sum();
        }
        if f.saved.iter().sum::<f64>() <= f.costs.0 {
            return Ok(Vec::new());
        }
        f.walk(0..n, 0)?;
        let mut found = f.found;
        found.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.things.start.cmp(&b.1.things.start)));
        // As many of the best as there is room for.
        let size = |r: ops::Rect| (r[2] - r[0]).max(0.0) * (r[3] - r[1]).max(0.0);
        let mut room = ROOM * size(area);
        let mut out: Vec<Plate> = Vec::new();
        for (_, p) in found {
            let takes = size(intersect(p.bounds, area));
            if out.len() < MOST && takes <= room {
                room -= takes;
                out.push(p);
            }
        }
        out.sort_by_key(|p| p.things.start);
        Ok(out)
    }
}

impl Cells {
    /// How many times layers `first` to `last` are gone through in a cell.
    fn times(&self, cell: usize, first: usize, last: usize) -> usize {
        let (most, a, b) = self.cells[cell];
        if first <= b && last >= a { most } else { 1 }
    }
}

impl Finder<'_> {
    /// The scope in `outer` that holds `s`; [`NONE`] when it is that itself,
    /// [`OUTSIDE`] when it is not in there.
    fn within(&self, mut s: u32, outer: u32) -> u32 {
        let mut last = NONE;
        while s != outer {
            if s == 0 {
                return OUTSIDE;
            }
            (last, s) = (s, self.look.scopes[s as usize].parent);
        }
        last
    }

    /// Looks for runs among the things in `all`, which are in `scope`.
    fn walk(&mut self, all: Range<usize>, scope: u32) -> Result<(), RenderError> {
        let mut run: Option<Run> = None;
        let mut i = all.start;
        while i < all.end {
            // What is in `scope` next: a thing, or a scope.
            let inner = self.within(self.look.things[i].scope, scope);
            let mut end = i + 1;
            while inner != NONE && end < all.end && self.within(self.look.things[end].scope, scope) == inner {
                end += 1;
            }
            let things = i..end;
            i = end;
            // (What is laid over the rest in any other way isn't a layer.)
            let kind = if inner == NONE {
                paint::FADE
            } else {
                self.look.scopes[inner as usize].kind & 127
            };
            let layer = matches!(kind, paint::FADE | paint::CHANGE | paint::BOTH);
            let one = match layer {
                true => self.one(&things, scope)?,
                false => None,
            };
            let Some(goes) = one else {
                if let Some(r) = run.take() {
                    self.end(r, scope);
                }
                if inner != NONE {
                    self.walk(things, inner)?;
                }
                continue;
            };
            let next = Run { things, goes };
            run = Some(match run.take() {
                None => next,
                Some(r) => match self.joined(&r, &next, scope)? {
                    Some(both) => both,
                    None => {
                        self.end(r, scope);
                        next
                    }
                },
            });
        }
        if let Some(r) = run {
            self.end(r, scope);
        }
        Ok(())
    }

    /// The two as one run, if they go as one.
    fn joined(&self, a: &Run, b: &Run, scope: u32) -> Result<Option<Run>, RenderError> {
        let goes = match (&a.goes, &b.goes) {
            (None, None) => None,
            (Some(g), _) if self.fits(&b.things, scope, g)? => Some(*g),
            (None, Some(g)) if self.fits(&a.things, scope, g)? => Some(*g),
            _ => return Ok(None),
        };
        Ok(Some(Run {
            things: a.things.start..b.things.end,
            goes,
        }))
    }

    /// How these things go, if they go as one: none, when they hold still.
    fn one(&self, things: &Range<usize>, scope: u32) -> Result<Option<Option<Goes>>, RenderError> {
        let still = |i: usize| self.held[i] || matches!(self.goes[i], Motion::Any | Motion::Still);
        let area = |b: ops::Rect| (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
        let mut most: Option<(f64, Goes)> = None;
        let mut all = true;
        for i in things.clone() {
            all &= still(i);
            match self.goes[i] {
                Motion::Own if !self.held[i] => return Ok(None),
                Motion::As(g, _) if most.is_none_or(|(a, _)| area(self.near[i]) > a) => {
                    most = Some((area(self.near[i]), g))
                }
                _ => {}
            }
        }
        if all && self.crops(things, scope, None)? {
            return Ok(Some(None));
        }
        Ok(match most {
            Some((_, g)) if self.fits(things, scope, &g)? => Some(Some(g)),
            _ => None,
        })
    }

    /// Whether these things are where `goes` puts them.
    fn fits(&self, things: &Range<usize>, scope: u32, goes: &Goes) -> Result<bool, RenderError> {
        let all = things.clone().all(|i| {
            let x = &self.look.things[i];
            let light = if x.light == UNLIT {
                0.0
            } else {
                self.look.lit_along(x, goes)
            };
            self.look.seen.larger * (self.goes[i].wants(goes, self.near[i]) + light) <= 1.0
        });
        Ok(all && self.crops(things, scope, Some(goes))?)
    }

    /// Whether the edges of all that crops some of these things inside `scope` are
    /// where `goes` puts them, or hold still.
    fn crops(&self, things: &Range<usize>, scope: u32, goes: Option<&Goes>) -> Result<bool, RenderError> {
        let still = [ops::Affine::IDENTITY; 3];
        let mut last = NONE;
        for x in &self.look.things[things.clone()] {
            // (Those that follow one another are mostly in the same.)
            if std::mem::replace(&mut last, x.scope) == x.scope {
                continue;
            }
            let mut s = x.scope;
            while s != scope {
                let of = &self.look.scopes[s as usize];
                s = of.parent;
                if of.crops() {
                    let (m, b) = self.look.crop_as(of)?;
                    if m.wants(goes.unwrap_or(&still), b) * self.look.seen.larger > 1.0 {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    /// All that is next to thing `i` in the same scope in `scope`, itself when it
    /// is in none.
    fn beside(&self, i: usize, all: &Range<usize>, scope: u32) -> Range<usize> {
        let of = |i: usize| self.within(self.look.things[i].scope, scope);
        let inner = of(i);
        let (mut from, mut to) = (i, i + 1);
        while inner != NONE && from > all.start && of(from - 1) == inner {
            from -= 1;
        }
        while inner != NONE && to < all.end && of(to) == inner {
            to += 1;
        }
        from..to
    }

    /// Notes what a run is worth, without the layers of limbs that go on
    /// elsewhere: how one part of a limb is lit depends on all of it.
    fn end(&mut self, run: Run, scope: u32) {
        let (things, all) = (&self.look.things, run.things);
        let limb = |i: usize| self.limbs.get(things[i].limb as usize);
        let open = |i: &usize| limb(*i).is_some_and(|&(from, to)| from < all.start || to > all.end);
        if let Some(i) = all.clone().find(open) {
            let not = self.beside(i, &all, scope);
            for things in [all.start..not.start, not.end..all.end] {
                if !things.is_empty() {
                    self.end(Run { things, ..run }, scope);
                }
            }
            return;
        }
        let shown = || all.clone().filter(|&i| !things[i].gone);
        let bounds = shown().fold(ops::EMPTY, |r, i| ops::union(r, self.all[i]));
        let near = shown().fold(ops::EMPTY, |r, i| ops::union(r, self.near[i]));
        // (What goes less than anyone can see holds still.)
        let spans = run.goes.map_or(0.0, |g| self.look.seen.spans(self.look.goes(&g, near)));
        let goes = run.goes.filter(|_| spans >= 1.0);
        if goes.is_some_and(|g| !carry::smooth(&g, near)) {
            return;
        }
        let saved: f64 = self.saved[all.clone()].iter().sum();
        let read = if goes.is_some() {
            self.costs.1
        } else {
            self.costs.1.min(1.0)
        };
        let reads = |(c, tiles): (usize, f64)| self.cells.times(c, all.start, all.end - 1) as f64 * tiles * read;
        let worth = saved - self.cells.under(near).map(reads).sum::<f64>() - self.costs.0;
        if worth > 0.0 {
            let plate = Plate {
                things: all,
                scope,
                goes,
                spans,
                bounds,
            };
            self.found.push((worth, plate));
        }
    }
}
