//! Motion blur draws what moves again at every sample. But much of it goes as
//! one: a figure a camera passes, its shadow and its glow, each a picture of its
//! own. Such a picture is the same at every sample, only elsewhere. It is drawn
//! once, at the frame's own time, and the canvas that shows it puts it where it
//! is at each sample.
//!
//! What a picture shows is known to go as one if all that it is made of does
//! ([`Motion`]), within what can be seen ([`near`]). Read between its texels (by
//! a curve that keeps edges sharp: canvas_items.slang), it is as close to the
//! blur of infinitely many samples as drawing it again at each of them is.

use crate::plan::{GroupKind, Plan, TexSource};
use crate::*;
use ultrafast_ops::ops::Form;

/// The shutter's start, the frame's own time and the shutter's end.
pub(crate) type Three = [f64; 3];

/// Whether something is the same at each of these.
pub(crate) fn same<T: PartialEq>([a, m, b]: &[T; 3]) -> bool {
    a == m && m == b
}

/// What `of` comes to at each of these, worked out once where they are one: the
/// shutter is open for no time when nothing is to be blurred.
pub(crate) fn at_each<T: Clone>(t: Three, of: impl Fn(f64) -> T) -> [T; 3] {
    match same(&t) {
        true => {
            let one = of(t[1]);
            [one.clone(), one.clone(), one]
        }
        false => t.map(of),
    }
}

/// Where something is at each of these that is somewhere (texels of the frame)
/// at the frame's time.
pub(crate) type Goes = [ops::Affine; 3];

/// How far off (texels) something may be at the shutter's ends that goes so far:
/// no more than what counts as still goes, and of what is blurred over a long way
/// no edge is anywhere in particular.
pub(crate) fn near(gone: f64) -> f64 {
    (gone / 64.0).max(1.0 / 4.0)
}

/// Into how many pieces the shutter is to be cut for what is `off` (texels) from
/// where it is taken to be, at its ends, to be [`near`] in each of them, when that
/// goes `gone`: up to 1, it is as it is.
pub(crate) fn pieces(off: f64, gone: f64) -> f64 {
    off / near(gone)
}

/// How many frames' worth of pictures that are drawn several times may be held.
const HELD: f64 = 8.0;

fn corners(b: ops::Rect) -> [(f64, f64); 4] {
    [(b[0], b[1]), (b[2], b[1]), (b[0], b[3]), (b[2], b[3])]
}

fn clip(a: ops::Rect, b: ops::Rect) -> ops::Rect {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])]
}

fn somewhere(b: &ops::Rect) -> bool {
    b[0] <= b[2] && b[1] <= b[3]
}

/// What holds all of `r` where `m` puts it.
pub(crate) fn moved(m: &ops::Affine, r: ops::Rect) -> ops::Rect {
    if !somewhere(&r) {
        return ops::EMPTY;
    }
    let at = corners(r).map(|(x, y)| m.apply(x, y));
    at.iter().fold(ops::EMPTY, |all, &(x, y)| ops::union(all, [x, y, x, y]))
}

/// Where something is while the shutter is open that is in these at its start,
/// its middle and end. (Smooth as it goes, it may be a little out of the way
/// between them.)
pub(crate) fn swept(at: [ops::Rect; 3]) -> ops::Rect {
    let all = at.into_iter().fold(ops::EMPTY, ops::union);
    if !somewhere(&all) {
        return ops::EMPTY;
    }
    let size = |r: &ops::Rect, k: usize| (r[k + 2] - r[k]).max(0.0);
    let more = [0, 1].map(|k| 2.0 + (size(&all, k) - size(&at[1], k)).max(0.0) / 4.0);
    [all[0] - more[0], all[1] - more[1], all[2] + more[0], all[3] + more[1]]
}

fn far((a, b): (f64, f64), (c, d): (f64, f64)) -> f64 {
    (a - c).hypot(b - d)
}

/// How far (texels) the point `p` goes while the shutter is open.
fn gone(goes: &Goes, p: (f64, f64)) -> f64 {
    let (a, b) = (goes[0].apply(p.0, p.1), goes[2].apply(p.0, p.1));
    far(a, b).max(far(a, p)).max(far(b, p))
}

/// Where `goes` puts something `s` of the way from the frame's time to the
/// shutter's end (-1: at its start): on a curve through the three places.
pub(crate) fn along(goes: &Goes, s: f64) -> ops::Affine {
    if same(goes) {
        return goes[1];
    }
    let [a, m, b] = [s * (s - 1.0) / 2.0, 1.0 - s * s, s * (s + 1.0) / 2.0];
    ops::Affine(std::array::from_fn(|k| {
        a * goes[0].0[k] + m * goes[1].0[k] + b * goes[2].0[k]
    }))
}

/// How far through the half of the shutter around the frame's time the instant
/// `t` is ([`along`]).
pub(crate) fn part_of(at: &Three, t: f64) -> f64 {
    let half = (at[2] - at[0]) / 2.0;
    if half > 0.0 { (t - at[1]) / half } else { 0.0 }
}

/// Whether where something in `b` is at any instant follows from these three
/// places. (Were it to turn around at the frame's time, it would be off by a
/// quarter of this: less than one sample is from the next, or [`near`].)
pub(crate) fn smooth(goes: &Goes, b: ops::Rect) -> bool {
    corners(b).into_iter().all(|p| {
        let (u, v) = (goes[0].apply(p.0, p.1), goes[2].apply(p.0, p.1));
        far(((u.0 + v.0) / 2.0, (u.1 + v.1) / 2.0), p) <= (gone(goes, p) / 8.0).max(1.0)
    })
}

/// How a picture goes, and where anything of it is (texels, at the frame's time).
pub(crate) type Going = (Motion, ops::Rect);

/// How a picture goes while the shutter is open.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Motion {
    /// It looks the same wherever it is: one color all over, or nothing.
    Any,
    Still,
    /// All that it shows goes as one. Some of it may go another way, or change
    /// how it looks a little: into how many pieces the shutter is to be cut for
    /// that not to be seen in any of them ([`pieces`]).
    As(Goes, f64),
    /// Something of it is another thing at each instant.
    Own,
}

impl Motion {
    /// That of what `at` puts somewhere (from any space of its own).
    pub fn of(at: &Goes) -> Motion {
        if same(at) {
            return Motion::Still;
        }
        match at[1].inverse() {
            Some(back) => Motion::As([at[0].mul(back), ops::Affine::IDENTITY, at[2].mul(back)], 0.0),
            None => Motion::Own,
        }
    }

    /// The same, when what it looks like changes, too: as much as something that
    /// is `off` (texels) at the shutter's ends, of what goes `gone`.
    pub fn off(self, off: f64, gone: f64) -> Motion {
        match (self, pieces(off, gone)) {
            (m, 0.0) => m,
            (_, k) if !k.is_finite() || k > 1e6 => Motion::Own,
            (Motion::Any | Motion::Still, k) => Motion::As([ops::Affine::IDENTITY; 3], k),
            (Motion::As(g, of), k) => Motion::As(g, of + k),
            (Motion::Own, _) => Motion::Own,
        }
    }

    /// Of what goes so in the space that `at` puts on the frame.
    pub fn under(self, at: &Goes) -> Motion {
        match self {
            Motion::Any | Motion::Own => self,
            Motion::Still => Motion::of(at),
            Motion::As(own, wants) => match at[1].inverse() {
                Some(back) => {
                    let of = |k: usize| at[k].mul(own[k]).mul(back);
                    // (What it is off is as much larger as it is.)
                    Motion::As([of(0), ops::Affine::IDENTITY, of(2)], wants * at[1].stretch().0)
                }
                None => Motion::Own,
            },
        }
    }

    /// Into how many pieces the shutter is to be cut for what is in `b` (texels,
    /// at the frame's time) and goes so to be where `goes` puts it, as far as can
    /// be seen ([`pieces`]).
    pub fn wants(&self, goes: &Goes, b: ops::Rect) -> f64 {
        let (own, wants) = match self {
            Motion::Any => return 0.0,
            Motion::Own => return f64::INFINITY,
            Motion::Still => ([ops::Affine::IDENTITY; 3], 0.0),
            Motion::As(own, wants) => (*own, *wants),
        };
        let more = |p: (f64, f64)| {
            let off = |k: usize| far(own[k].apply(p.0, p.1), goes[k].apply(p.0, p.1));
            pieces(off(0).max(off(2)), gone(goes, p))
        };
        let more = corners(b).into_iter().map(more).fold(0.0, f64::max);
        // (How far off it is in between is known of what goes on smoothly.)
        if more > 1.0 / 16.0 && !smooth(&own, b) {
            f64::INFINITY
        } else {
            wants + more
        }
    }

    /// Of the same, spread out by `by` texels (a deviation): how far off it may be
    /// goes with that.
    pub fn spread(self, by: f64) -> Motion {
        match self {
            Motion::As(goes, wants) => Motion::As(goes, wants / by.max(1.0)),
            _ => self,
        }
    }

    /// How all of these go, each in the area with it.
    pub fn all(of: &[Going]) -> Motion {
        if of.iter().any(|(m, _)| *m == Motion::Own) {
            return Motion::Own;
        }
        // (As the largest that goes does.)
        let area = |b: &ops::Rect| (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
        let mut goes: Option<(&Goes, f64)> = None;
        for (m, b) in of {
            if let Motion::As(g, _) = m
                && goes.is_none_or(|(_, most)| area(b) > most)
            {
                goes = Some((g, area(b)));
            }
        }
        let Some((&goes, _)) = goes else {
            return match of.iter().all(|(m, _)| *m == Motion::Any) {
                true => Motion::Any,
                false => Motion::Still,
            };
        };
        // (What is nowhere to be seen goes as it likes.)
        let seen = || of.iter().filter(|(m, b)| *m != Motion::Any && somewhere(b));
        let whole = seen().fold(ops::EMPTY, |r, (_, b)| ops::union(r, *b));
        if !somewhere(&whole) {
            return Motion::As(goes, 0.0);
        }
        let wants = |goes: &Goes| match smooth(goes, whole) {
            true => seen().map(|(m, b)| m.wants(goes, *b)).fold(0.0, f64::max),
            false => f64::INFINITY,
        };
        let mut best = (goes, wants(&goes));
        // (Or halfway between that and what goes most differently, or not at all,
        // when what goes hardly does.)
        if best.1 > 1.0 {
            let still = [ops::Affine::IDENTITY; 3];
            let other = seen()
                .map(|(m, b)| (m.wants(&goes, *b), m))
                .max_by(|a, b| a.0.total_cmp(&b.0));
            let other = match other {
                Some((_, Motion::As(g, _))) => *g,
                _ => still,
            };
            let mid = |k: usize| ops::Affine(std::array::from_fn(|i| (goes[k].0[i] + other[k].0[i]) / 2.0));
            for g in [[mid(0), mid(1), mid(2)], still] {
                let n = wants(&g);
                if n < best.1 {
                    best = (g, n);
                }
            }
        }
        match best.1.is_finite() {
            true => Motion::As(best.0, best.1),
            false => Motion::Own,
        }
    }
}

/// A picture that is drawn once for many samples, or a few times, each time for
/// some that follow one another: at the instants where those have their middle.
#[derive(Debug, Clone)]
pub(crate) struct Carry {
    /// How it goes.
    pub goes: Goes,
    at: Three,
    /// The frame's samples, and when it is drawn.
    samples: usize,
    pub times: std::sync::Arc<[f64]>,
}

impl Carry {
    /// That is drawn `pieces` times for so many `samples`.
    fn new(goes: Goes, at: Three, pieces: usize, samples: usize) -> Carry {
        let times = sample_times(at[1], at[2] - at[0], samples as u32);
        let of = |k: usize| {
            let (first, past) = canvas::stop(k, pieces, samples);
            times[first..past].iter().sum::<f64>() / (past - first) as f64
        };
        let times = match pieces {
            1 => std::sync::Arc::from([at[1]]),
            _ => (0..pieces).map(of).collect(),
        };
        Carry {
            goes,
            at,
            samples,
            times,
        }
    }

    /// How many times it is drawn.
    pub fn pieces(&self) -> usize {
        self.times.len()
    }

    /// Where what it shows is at the instant `t`, from where that was drawn.
    pub fn put(&self, t: f64) -> ops::Affine {
        let to = along(&self.goes, part_of(&self.at, t));
        if self.pieces() == 1 {
            return to;
        }
        let of = (t - self.at[0]) / (self.at[2] - self.at[0]).max(f64::MIN_POSITIVE);
        let s = ((of * self.samples as f64).max(0.0) as usize).min(self.samples - 1);
        let from = along(
            &self.goes,
            part_of(&self.at, self.times[s * self.pieces() / self.samples]),
        );
        // (At no size it shows nothing.)
        from.inverse().map_or(ops::Affine([0.0; 6]), |back| to.mul(back))
    }
}

/// The groups of a frame that are drawn as [`Carry`] says and moved by the
/// canvases that show them.
#[derive(Debug, Default)]
pub(crate) struct Carried {
    /// By group (none: it is drawn as ever).
    of: Vec<Option<Carry>>,
}

impl Carried {
    pub fn any(&self) -> bool {
        self.of.iter().any(Option::is_some)
    }

    /// Group `g`, if it is one.
    pub fn get(&self, g: usize) -> Option<&Carry> {
        self.of.get(g)?.as_ref()
    }

    /// How many times group `g` is drawn, if not at every sample.
    pub fn pieces(&self, g: usize) -> usize {
        self.get(g).map_or(1, Carry::pieces)
    }

    /// How often some of them are drawn, more than once: the most first.
    pub fn counts(&self) -> Vec<usize> {
        let mut all: Vec<usize> = self.of.iter().flatten().map(Carry::pieces).filter(|n| *n > 1).collect();
        all.sort_unstable_by(|a, b| b.cmp(a));
        all.dedup();
        all
    }

    /// When those are drawn that are drawn so many times.
    pub fn times(&self, pieces: usize) -> &[f64] {
        let one = self.of.iter().flatten().find(|c| c.pieces() == pieces);
        one.map_or(&[], |c| &c.times[..])
    }

    /// Where group `g` was drawn that is moved, from where it shows at the
    /// instant `t`: a texel is `px` frame px, which both are in.
    pub fn back(&self, g: usize, t: f64, px: f64) -> Option<ops::Affine> {
        let back = self.get(g)?.put(t).inverse();
        // (At no size it shows nothing.)
        Some(back.map_or(ops::Affine([0.0; 6]), |m| {
            ops::Affine::scale(px, px)
                .mul(m)
                .mul(ops::Affine::scale(1.0 / px, 1.0 / px))
        }))
    }
}

impl Renderer {
    /// Finds what goes as one among the groups that are `live` and tells the
    /// canvases that show it. Those are drawn for every one of the `samples` then
    /// (`here`), what they show is not. `moving`: the nodes that move.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn carry(
        &mut self,
        plan: &Plan,
        doc: &Document,
        moving: &[bool],
        live: &[bool],
        here: &mut [bool],
        at: Three,
        samples: usize,
    ) -> Result<Carried, RenderError> {
        let ng = plan.groups.len();
        let none = Carried::default();
        if self.mb_full {
            return Ok(none);
        }
        let from = |g: usize| {
            plan.groups[g].textures.iter().filter_map(|ts| match *ts {
                TexSource::Group(s) => Some(s),
                _ => None,
            })
        };
        // Those that would be drawn a sample at a time. (A canvas that nothing
        // reads at each of them draws all of them in one go.)
        let canvas = |g: usize| plan.groups[g].kind == GroupKind::Canvas && !plan.post[g];
        let mut sampled = here.to_vec();
        self.sample_what_meets(plan, live, &mut sampled);
        let phase = mb_phases(plan, &sampled, live);
        let mut kept: Vec<bool> = (0..ng).map(|g| phase[g] % 2 == 1 && !canvas(g)).collect();
        for g in (0..ng).filter(|&g| phase[g] % 2 == 1) {
            for s in from(g).filter(|&s| phase[s] == phase[g]) {
                (kept[g], kept[s]) = (true, true);
            }
        }
        // And that only canvases show, or others that go along.
        let along = |g: usize| canvas(g) || matches!(plan.groups[g].kind, GroupKind::Fused | GroupKind::Blur);
        let mut read = vec![false; ng];
        for g in (0..ng).rev() {
            kept[g] &= live[g] && read[g] && !plan.post[g];
            for s in from(g).filter(|_| live[g]) {
                read[s] = true;
                kept[s] &= canvas(g) || kept[g] && along(g);
            }
        }
        if !kept.contains(&true) {
            return Ok(none);
        }
        // (And what they are made of.)
        let mut shown = kept.clone();
        for g in (0..ng).rev().filter(|&g| live[g]) {
            for s in from(g) {
                shown[s] |= shown[g];
            }
        }
        // How each of them goes; the others only whether they do. And how many
        // times it would be drawn for what shows it as it is.
        let still = |m: Going| matches!(m.0, Motion::Any | Motion::Still);
        let fewest = doc.format.motion_blur.map_or(1, |m| m.samples) as f64;
        let times = |wants: f64| match wants <= 1.0 {
            true => 1,
            false => canvas::stops(wants.max(fewest).max(2.0), samples),
        };
        let whole = [0.0, 0.0, self.view.w as f64, self.view.h as f64];
        let frame = [self.view.w, self.view.h].map(i64::from);
        // (What is just outside comes in, or is spread there.)
        let more = whole[2].max(whole[3]) / 8.0;
        let about = [-more, -more, whole[2] + more, whole[3] + more];
        let mut goes: Vec<Going> = vec![(Motion::Any, whole); ng];
        let mut own = vec![1; ng];
        let mut moves = here.to_vec();
        for g in (0..ng).filter(|&g| live[g]) {
            moves[g] |= from(g).any(|s| moves[s]);
            goes[g] = match (moves[g], kept[g]) {
                (true, false) => (Motion::Own, whole),
                (false, _) if !shown[g] => (Motion::Still, whole),
                (_, _) => {
                    let (m, b) = self.motion(plan, doc, g, (moves[g], moving), &goes, at, about)?;
                    // (What isn't drawn at each sample is one picture for all.)
                    let m = if !moves[g] && m == Motion::Own {
                        Motion::Still
                    } else {
                        m
                    };
                    (m, clip(b, about))
                }
            };
            own[g] = match goes[g].0 {
                Motion::As(_, wants) => times(wants * self.canvases.larger(plan, doc, g)),
                _ => 1,
            };
            // (What is drawn once reads what is.)
            kept[g] &= match &goes[g].0 {
                Motion::As(m, _) => in_one(m, about, plan.groups[g].kind, frame),
                _ => false,
            };
            kept[g] &= from(g).all(|s| kept[s] || !moves[s] || still(goes[s]));
        }
        let moves = |s: &usize| moves[*s] && !still(goes[*s]);
        // Of a frame, how much it is of (what is around it, too).
        let part = |[x0, y0, x1, y1]: ops::Rect| (x1 - x0).max(0.0) * (y1 - y0).max(0.0) / (whole[2] * whole[3]);
        let count = loop {
            // What isn't a canvas reads what it is made of as that is, so that is
            // drawn whenever it is: for every sample, too. A canvas can move it.
            loop {
                let before = kept.iter().filter(|k| **k).count();
                for g in (0..ng).rev().filter(|&g| live[g]) {
                    kept[g] &= from(g).filter(moves).all(|s| kept[s]);
                    if !kept[g] && !canvas(g) {
                        from(g).filter(moves).for_each(|s| kept[s] = false);
                    }
                }
                if before == kept.iter().filter(|k| **k).count() {
                    break;
                }
            }
            // How many times each is drawn: as often as what reads it is, or as it
            // goes itself for a canvas, though no more often than that is drawn. (A
            // glow spreads what is a little off so far that nobody can tell.)
            let mut count = vec![1; ng];
            for g in (0..ng).rev().filter(|&g| live[g]) {
                for s in from(g).filter(|&s| kept[s]).filter(moves) {
                    count[s] = count[s].max(match (canvas(g), kept[g]) {
                        (true, false) => own[s],
                        (true, true) => own[s].min(count[g]),
                        (false, _) => count[g],
                    });
                }
            }
            // (At the same times as whatever else it is read with. Each of a
            // canvas's own times is in one of theirs.)
            loop {
                let before: usize = count.iter().sum();
                for g in (0..ng).rev().filter(|&g| live[g] && kept[g]) {
                    let sources: Vec<usize> = from(g).filter(moves).collect();
                    if canvas(g) && sources.iter().all(|&s| count[g].is_multiple_of(count[s])) {
                        continue;
                    }
                    let most = sources.iter().map(|&s| count[s]).fold(count[g], usize::max);
                    count[g] = most;
                    for s in sources {
                        if !canvas(g) || !most.is_multiple_of(count[s]) {
                            count[s] = most;
                        }
                    }
                }
                if before == count.iter().sum::<usize>() {
                    break;
                }
            }
            // (For less than a quarter it isn't worth it.)
            let dear = |g: &usize| kept[*g] && count[*g] > 1 && 4 * count[*g] > 3 * samples;
            let dear: Vec<usize> = (0..ng).filter(dear).collect();
            if !dear.is_empty() {
                dear.iter().for_each(|&g| kept[g] = false);
                continue;
            }
            // Those that are drawn several times are all kept until something has
            // moved them.
            let shown = |s: usize| {
                let by = |g: usize| canvas(g) && live[g] && !(kept[g] && count[g] == count[s]);
                (0..ng).any(|g| by(g) && from(g).any(|k| k == s))
            };
            let all: Vec<(f64, usize)> = (0..ng)
                .filter(|&g| kept[g] && count[g] > 1 && shown(g))
                .map(|g| (count[g] as f64 * part(goes[g].1), g))
                .collect();
            if all.iter().map(|h| h.0).sum::<f64>() <= HELD {
                break count;
            }
            let most = all.iter().max_by(|a, b| a.0.total_cmp(&b.0));
            most.iter().for_each(|m| kept[m.1] = false);
        };
        if !kept.contains(&true) {
            return Ok(none);
        }
        let carried: Vec<Option<Carry>> = (0..ng)
            .map(|g| match goes[g].0 {
                Motion::As(m, _) if kept[g] => Some(Carry::new(m, at, count[g], samples)),
                _ => None,
            })
            .collect();
        for g in (0..ng).filter(|&g| live[g]) {
            here[g] &= !kept[g];
            if !canvas(g) {
                continue;
            }
            let node = plan.groups[g].canvas.as_ref().expect("a canvas").node;
            for (k, ts) in plan.groups[g].textures.iter().enumerate() {
                if let TexSource::Group(s) = *ts
                    && let Some(c) = &carried[s]
                    && !(kept[g] && count[g] == count[s])
                {
                    here[g] |= self.canvases.carry(node, k, c) && !kept[g];
                }
            }
        }
        Ok(Carried { of: carried })
    }

    /// Where the groups `only`, which are drawn at several instants of the
    /// shutter, may show anything at any of them (frame px). `content`: where
    /// the others do.
    pub(crate) fn spots(
        &mut self,
        plan: &Plan,
        doc: &Document,
        only: &[bool],
        content: &[ops::Rect],
        at: Three,
    ) -> Result<Vec<Option<ops::Rect>>, RenderError> {
        let px = self.view.px as f64;
        let mut spots: Vec<Option<ops::Rect>> = vec![None; only.len()];
        for g in (0..only.len()).filter(|&g| only[g]) {
            let gr = &plan.groups[g];
            let when = |k: usize| At { t: at[k], frame: at[1] };
            let of = |k: usize| match gr.textures[k] {
                TexSource::Group(s) => match (spots[s], self.mb_pieces.get(&s)) {
                    (Some(b), _) => b,
                    (None, Some(all)) => all.iter().map(extent).fold(ops::EMPTY, ops::union),
                    (None, None) => content[s],
                },
                _ => ops::UNBOUNDED,
            };
            let b = match gr.kind {
                GroupKind::Canvas => {
                    let node = gr.canvas.as_ref().expect("a canvas").node;
                    let look = self.canvases.look(plan, doc, node)?;
                    look.over(&|k| of(k).map(|v| v / px)).map(|v| v * px)
                }
                GroupKind::Blur => {
                    let pn = &plan.nodes[gr.root];
                    let from = of(0);
                    swept([0, 1, 2].map(|k| match local_time(pn, when(k)) {
                        (lt, true) => {
                            let radius = doc.nodes[&pn.id].params.get("radius").and_then(|p| p.eval_vals(lt));
                            let radius = radius.and_then(|v| v.first().copied()).unwrap_or(8.0);
                            Spread::of(pn, doc, when(k), radius).grow(from)
                        }
                        (_, false) => from,
                    }))
                }
                GroupKind::Fused => {
                    let none = HashMap::new();
                    swept([0, 1, 2].map(|k| subtree_bounds(plan, gr, gr.root, doc, when(k), &none, &of, &endless)))
                }
                _ => ops::UNBOUNDED,
            };
            spots[g] = Some(b);
        }
        Ok(spots)
    }

    /// How group `g` goes (some of it moves, or nothing), when those it reads go
    /// as `goes` says.
    fn motion(
        &mut self,
        plan: &Plan,
        doc: &Document,
        g: usize,
        (moves, moving): (bool, &[bool]),
        goes: &[Going],
        at: Three,
        about: ops::Rect,
    ) -> Result<Going, RenderError> {
        let gr = &plan.groups[g];
        let d = 1.0 / self.view.px as f64;
        let (device, back) = (ops::Affine::scale(d, d), ops::Affine::scale(1.0 / d, 1.0 / d));
        let whole = [0.0, 0.0, self.view.w as f64, self.view.h as f64];
        let read = |ts: &TexSource| match *ts {
            TexSource::Group(s) => goes[s],
            _ => (Motion::Still, whole),
        };
        let when = |k: usize| At { t: at[k], frame: at[1] };
        Ok(match gr.kind {
            GroupKind::Canvas => {
                let node = gr.canvas.as_ref().expect("a canvas").node;
                let look = self.canvases.look(plan, doc, node)?;
                match moves {
                    true => look.motion(&|k| read(&gr.textures[k]))?,
                    false => (Motion::Still, look.on(&|k| read(&gr.textures[k]).1)),
                }
            }
            GroupKind::Raster => {
                let rc = gr.raster.as_ref().expect("a vector layer");
                if moving[rc.node] {
                    return Ok((Motion::Own, whole));
                }
                let of = |k: usize| device.mul(absorbed(plan, doc, &rc.transforms, when(k)));
                (Motion::of(&[of(0), of(1), of(2)]), whole)
            }
            GroupKind::Blur => {
                let pn = &plan.nodes[gr.root];
                let (from, b) = gr.textures.first().map_or((Motion::Any, whole), read);
                let radius = |n: &ultrafast_graph::Node| {
                    n.params
                        .get("radius")
                        .and_then(|p| p.eval_vals(local_time(pn, when(1)).0))
                };
                let radius = doc.nodes.get(&pn.id).and_then(radius).and_then(|v| v.first().copied());
                let spread = Spread::of(pn, doc, when(1), radius.unwrap_or(8.0));
                let more = spread.reach() * d;
                let b = [b[0] - more, b[1] - more, b[2] + more, b[3] + more];
                // A scene is cut at the frame before it is blurred (reach.rs).
                // That edge stays put even when everything in the scene moves.
                // A single vector layer is drawn past the frame for the blur.
                let cut = || {
                    let Some(TexSource::Group(s)) = gr.textures.first() else {
                        return false;
                    };
                    let source = &plan.groups[*s];
                    match source.kind {
                        GroupKind::Canvas => source
                            .canvas
                            .as_ref()
                            .is_some_and(|c| !canvas::alone(&doc.nodes[&plan.nodes[c.node].id])),
                        GroupKind::Fused | GroupKind::Stack => true,
                        _ => false,
                    }
                };
                let goes = match from {
                    _ if moving[gr.root] => Motion::Own,
                    Motion::As(..) if pn.under.is_empty() && clip(b, whole) != b && cut() => Motion::Own,
                    // (It spreads as what it was pushed under does; or all
                    // around the same, however that is turned.)
                    Motion::As(m, _) if pn.under.is_empty() && !m.iter().all(turns) => Motion::Own,
                    m if local_time(pn, when(1)).1 => m.spread(spread.0[0].0.min(spread.0[1].0) * d),
                    m => m,
                };
                (goes, b)
            }
            GroupKind::Fused => {
                let mut own: HashMap<usize, Going> = HashMap::new();
                let mut nodes = gr.nodes.clone();
                nodes.sort_unstable();
                for i in nodes {
                    let pn = &plan.nodes[i];
                    let of = |c: usize| match own.get(&c) {
                        Some(m) => *m,
                        None => goes.get(plan.group_of[c]).copied().unwrap_or((Motion::Own, whole)),
                    };
                    let all: Vec<Going> = pn.inputs.iter().map(|&c| of(c)).collect();
                    let stays = all.iter().all(|m| matches!(m.0, Motion::Any | Motion::Still));
                    let own_way = (Motion::Own, whole);
                    let m = if pn.gated && !local_time(pn, when(1)).1 {
                        ops::passthrough(pn.def, all.len()).map_or((Motion::Any, whole), |k| all[k])
                    } else if pn.def.name == "transform" && all.len() == 1 {
                        let node = &doc.nodes[&pn.id];
                        let of = |k: usize| {
                            let m = ops::transform_affine(node, &doc.format, local_time(pn, when(k)).0);
                            device.mul(m).mul(back)
                        };
                        let (m, b) = all[0];
                        let b = clip(moved(&of(1), b), about);
                        match moving[i] || !stays {
                            true => (m.under(&[of(0), of(1), of(2)]), b),
                            false => (m, b),
                        }
                    } else if moving[i] {
                        own_way
                    } else if pn.def.name == "solid" {
                        (Motion::Any, whole)
                    } else if pn.def.form == Form::Map && pn.def.name != "crop" {
                        let seen = all.iter().filter(|(m, _)| *m != Motion::Any);
                        let on = seen.fold(ops::EMPTY, |r, (_, b)| ops::union(r, *b));
                        (Motion::all(&all), on)
                    } else if stays {
                        (Motion::Still, whole)
                    } else if pn.def.form == Form::Custom {
                        // (Of what hardly goes it always makes the same.)
                        let still = [ops::Affine::IDENTITY; 3];
                        let wants = all.iter().map(|(m, b)| m.wants(&still, *b)).fold(0.0, f64::max);
                        match wants.is_finite() {
                            true => (Motion::As(still, wants), whole),
                            false => own_way,
                        }
                    } else {
                        own_way
                    };
                    own.insert(i, m);
                }
                own.get(&gr.root).copied().unwrap_or((Motion::Own, whole))
            }
            _ => (Motion::Own, whole),
        })
    }
}

/// Whether a picture of that kind holds all that is seen in `about` (texels) of
/// one that goes so. What goes farther than that shows nothing there, drawn
/// once: a gradient stretched to one color moves by many frames.
fn in_one(goes: &Goes, about: ops::Rect, kind: GroupKind, frame: [i64; 2]) -> bool {
    let from = goes.iter().filter_map(|m| m.inverse());
    let all = from.fold(about, |all, back| ops::union(all, moved(&back, about)));
    let size = [all[2] - all[0], all[3] - all[1]].map(|v| v.ceil() as i64);
    reach::fits(size, frame, reach::most(kind, frame))
}

/// Whether `m` turns and moves only, or scales next to nothing: what is spread
/// the same all around stays so.
fn turns(m: &ops::Affine) -> bool {
    let (most, least) = m.stretch();
    most <= 1.0 + 1.0 / 32.0 && least >= 1.0 - 1.0 / 32.0
}
