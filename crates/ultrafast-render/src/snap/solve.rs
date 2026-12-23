//! What holds work out at a moment. Everything here is plain numbers: which
//! hold counts, then transforms multiplied in a known order.

use super::hands::Tips;
use super::places::{self, Beside, P, Point, Spot, Step, When, apply, film_time, local, product, turns};
use crate::ops::Affine;
use std::sync::{Arc, OnceLock};
use ultrafast_graph::computed::{Motion, Shared, guessed, settled};
use ultrafast_graph::rig::Rig;
use ultrafast_graph::snap::{self, Hold, Now, Span, Stand, Then, Turn};
use ultrafast_graph::{Computed, Format, Param, Timing};

/// Seconds an arm or leg takes to get to what it is told to hold, and to let
/// go, when its hold doesn't say.
const LIMB: f64 = 0.3;

/// What holds move.
pub(crate) enum Moves {
    /// A drawing: a transform over it. Numbers: x, y, rotation, skew, scale.
    Drawing,
    /// An arm or leg. Numbers: where it reaches, how much, and how much of
    /// that its body leans for it. (What gets there: [`Solved::brings`].)
    Limb {
        rig: Arc<Rig>,
        top: usize,
        bones: Vec<Touching>,
        chain: Vec<Timing>,
    },
    /// A param that is a point. Numbers: the point.
    Param,
    /// A camera's `look`: where the frame's middle is, and the depth of the
    /// layer its point is on, a hold.
    Look { home: P, depths: Vec<Option<Spot>> },
    /// A figure's `look`. Numbers: the point, and how much it turns there
    /// (`amount`: as much as it was told).
    Gaze { amount: Option<Param> },
}

/// A bone lines stick by a point of it.
pub(crate) struct Touching {
    pub bone: usize,
    /// Where on it, without a hold.
    pub own: Option<Param>,
}

impl Moves {
    /// The numbers of something nothing holds.
    fn rest(&self) -> Vec<f64> {
        match self {
            Moves::Drawing => numbers(Affine::IDENTITY),
            Moves::Limb { .. } => vec![0.0; 4],
            Moves::Param => vec![0.0; 2],
            Moves::Look { home, .. } => home.to_vec(),
            Moves::Gaze { .. } => vec![0.0; 3],
        }
    }
}

/// Seconds in which a thing turns to how a hand has it, and from that.
const TURNS: f64 = 0.28;

/// A hold, with where its two ends are.
pub(crate) struct Held {
    pub hold: Hold,
    /// How what it is stuck to is seen beside it, by each of [`Solved::ways`].
    pub beside: Vec<Beside>,
    /// The point of what it is stuck to (a place: in what is moved is in).
    pub to: Point,
    /// The point that is stuck, from what is moved.
    pub by: Point,
    /// The figure it is stuck to has a place for it among its own drawings.
    pub slot: bool,
    /// Degrees what is stuck is turned there besides (a pen, along the
    /// fingers).
    pub aside: f64,
    /// A hand has it by its grip: what it doesn't take or leave as it is to be
    /// held turns as it does.
    pub eases: bool,
    /// It is kept upright there, whatever the hand does, but for these.
    pub upright: Option<Tips>,
    /// Where the other hand has it: this one's place is on the way there when
    /// its own is out of reach.
    pub slides: Option<Point>,
    /// Where it has what it moves when it lets go.
    left: OnceLock<Affine>,
    /// How much (0..1) a hand had it then.
    had: OnceLock<f64>,
    /// What [`Solved::slid`] says of the moment it takes it.
    taken: OnceLock<(f64, f64)>,
    /// How much (0..1) a body leans for its hand there then.
    leans: OnceLock<f64>,
    /// What is drawn at the size it had when it was taken: that size, over
    /// the size of where it is stuck then.
    size: OnceLock<f64>,
}

impl Held {
    pub fn new(hold: Hold, beside: Vec<Beside>, to: Point, by: Point) -> Held {
        Held {
            hold,
            beside,
            to,
            by,
            slot: false,
            aside: 0.0,
            eases: false,
            upright: None,
            slides: None,
            left: OnceLock::new(),
            had: OnceLock::new(),
            taken: OnceLock::new(),
            leans: OnceLock::new(),
            size: OnceLock::new(),
        }
    }

    /// Everything that moves one of its ends against the other.
    fn steps(&self) -> impl Iterator<Item = &Vec<Step>> {
        let sides = self.beside.iter().flat_map(|b| [&b.mine, &b.theirs]);
        sides.chain([&self.to.steps, &self.by.steps])
    }

    /// What can't be followed on the way between its ends.
    pub fn lost(&self) -> Option<(&ultrafast_graph::NodeId, &str)> {
        self.steps().find_map(|s| places::lost(s))
    }

    /// How large what is stuck is made for what it is stuck to, when both say
    /// how large they are there.
    fn fit(&self) -> Option<f64> {
        let (to, by) = (self.to.size?, self.by.size?);
        (by > 0.0).then(|| to / by)
    }

    /// Whether anything about where it puts things changes with time.
    fn changes(&self) -> bool {
        let h = &self.hold;
        let moves = |p: &Option<Param>| p.as_ref().is_some_and(Param::is_animated);
        self.steps().any(|s| places::any_moves(s))
            || self.to.at.moves()
            || self.by.at.moves()
            || moves(&h.offset)
            || moves(&h.along)
            || self.upright.as_ref().is_some_and(Tips::moves)
            || matches!(&h.turn, Some(Turn::With(d)) if d.is_animated())
    }
}

/// How much of the way between two places it is, `u` of the way along: each
/// place counts as much as it is told to.
fn share(from: f64, to: f64, u: f64) -> f64 {
    if from == to {
        return u;
    }
    let (a, b) = (from * (1.0 - u), to * u);
    match a + b > 0.0 {
        true => b / (a + b),
        false if to > 0.0 => 1.0,
        false => 0.0,
    }
}

/// `s` of the way from `a` to `b`.
fn mixed(a: P, b: P, s: f64) -> P {
    match s > 0.0 {
        true => [a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s],
        false => a,
    }
}

/// A point of what is drawn on one bone, as one of what is drawn on another
/// that moves with it.
fn carried(rig: &Rig, from: usize, p: P, on: usize, t: f64) -> Option<P> {
    if from == on {
        return Some(p);
    }
    let back = Affine(rig.bone_posed(on, t)).inverse()?;
    Some(apply(back.mul(Affine(rig.bone_posed(from, t))), p))
}

/// The end of the limb a bone is on, as a point of what is drawn on that.
fn end_on(rig: &Rig, on: usize, t: f64) -> Option<P> {
    let (low, end) = rig.lower(rig.limb(on)?)?;
    // (A hand turns on it.)
    match end == rig.pivot(on) {
        true => Some(end),
        false => carried(rig, low, end, on, t),
    }
}

/// A value worked out once, from numbers that are known. (Working it out may
/// ask for it: a thing that waits for itself goes round and stops elsewhere.)
fn kept<T: Copy>(cell: &OnceLock<T>, work: impl FnOnce() -> T) -> T {
    if let Some(v) = cell.get() {
        return *v;
    }
    let (v, known) = settled(work);
    if known {
        let _ = cell.set(v);
    }
    v
}

/// How much a point without a hold counts.
fn much((_, mix): &(Param, Option<Param>), t: f64) -> f64 {
    let v = mix.as_ref().and_then(|w| w.eval(t));
    v.and_then(|v| v.first().copied()).unwrap_or(1.0).clamp(0.0, 1.0)
}

/// Clocks whose windows must all be open, for any of a few.
pub(crate) type Windows = Vec<Vec<Vec<Timing>>>;

/// Something holds move, all worked out.
pub(crate) struct Solved {
    pub moves: Moves,
    pub fmt: Format,
    /// The clock of what reads it.
    pub reader: Vec<Timing>,
    /// The clock of its lists.
    pub list: Vec<Timing>,
    /// The ways it is seen that are not alike (two cameras on one scene): the
    /// clocks whose windows must be open for each.
    pub ways: Vec<Windows>,
    /// By when they begin, as `spans`.
    pub holds: Vec<Held>,
    pub spans: Vec<Span>,
    /// What it was told without a hold (a place to reach or a point, and how
    /// much), on its node's clock.
    pub own: Option<(Param, Option<Param>)>,
}

impl Solved {
    pub fn when(&self, t: f64) -> When {
        When::of(film_time(&self.reader, t), self.fmt.fps.max(1e-6))
    }

    /// The ways it is seen at a moment.
    pub fn seen_by(&self, when: When) -> impl Iterator<Item = usize> {
        let open = move |c: &Vec<Timing>| ultrafast_graph::resolve_chain(c, when.frame).is_some();
        let seen = move |w: &&Windows| w.iter().any(|clocks| clocks.iter().all(open));
        (0..self.ways.len()).filter(move |k| seen(&&self.ways[*k]))
    }

    /// The way that counts at a moment.
    fn way(&self, when: When) -> usize {
        match self.ways.len() {
            0 | 1 => 0,
            _ => self.seen_by(when).next().unwrap_or(0),
        }
    }

    fn now(&self, when: When) -> Now {
        let (t, frame) = (local(&self.list, when.t), local(&self.list, when.frame));
        match self.moves {
            Moves::Drawing => snap::now(&self.spans, t, frame, true, 0.0),
            Moves::Limb { .. } | Moves::Gaze { .. } => snap::now(&self.spans, t, frame, false, LIMB),
            Moves::Param | Moves::Look { .. } => snap::now(&self.spans, t, frame, false, 0.0),
        }
    }

    /// The last moment a hold still holds. (Not the one it lets go at: by
    /// then what it was stuck to may be stuck to it, a cup that was reached
    /// for and is now in the hand.)
    fn end(&self, i: usize) -> When {
        When::just_before(film_time(&self.list, self.spans[i].until))
    }

    fn eval(&self, p: &Option<Param>, when: When) -> Option<Vec<f64>> {
        p.as_ref()?.eval(local(&self.list, when.t))
    }

    /// From what hold `i` is stuck to, to what is moved: both as they are
    /// shown, side by side.
    fn across(&self, i: usize, when: When) -> Affine {
        let b = &self.holds[i].beside[self.way(when)];
        let mine = product(&b.mine, &self.fmt, when);
        let theirs = product(&b.theirs, &self.fmt, when);
        // (Shown at no size it is nowhere.)
        match mine.inverse() {
            Some(back) => back.mul(theirs),
            None => Affine::scale(0.0, 0.0),
        }
    }

    /// From what hold `i` is on to what is moved: the px its point is in.
    fn onto(&self, i: usize, when: When) -> Affine {
        self.across(i, when)
            .mul(product(&self.holds[i].to.steps, &self.fmt, when))
    }

    /// The point that is stuck, where it is without this hold: in what is
    /// moved is in.
    fn free(&self, i: usize, when: When) -> P {
        let by = &self.holds[i].by;
        let at = by.at.at(when);
        match (&self.moves, &by.bone) {
            (Moves::Limb { rig, chain, .. }, Some(b)) => {
                apply(Affine(rig.bone_posed(b.bone, local(chain, when.t))), at)
            }
            _ => apply(product(&by.steps, &self.fmt, when), at),
        }
    }

    /// The place hold `i` puts the point that is stuck.
    fn spot(&self, i: usize, when: When) -> P {
        self.taken(i, when).0
    }

    /// The same, and how much (0..1) it is there: a second hand doesn't go to
    /// a thing it is nowhere near.
    pub fn taken(&self, i: usize, when: When) -> (P, f64) {
        let h = &self.holds[i];
        let (mut q, mut much) = (self.own_place(i, when), 1.0);
        if let Some(from) = self.others(i, when) {
            // (On its way there it goes to where it will have it.)
            let take = self.spans[i].from;
            let (far, had) = match take.is_finite() && local(&self.list, when.t) < take {
                true => kept(&h.taken, || self.slid(i, When::at(film_time(&self.list, take)))),
                false => self.slid(i, when),
            };
            (q, much) = (mixed(from, q, far), had);
        }
        if let Some([x, y, ..]) = self.eval(&h.hold.offset, when).as_deref() {
            let s = self.size(i, when);
            q = [q[0] + x * s, q[1] + y * s];
        }
        (q, much)
    }

    /// The place hold `i` is told to put it, wherever a hand gets to.
    fn own_place(&self, i: usize, when: When) -> P {
        let h = &self.holds[i];
        let onto = self.onto(i, when);
        let at = match &h.to.line {
            None => h.to.at.at(when),
            Some(line) => match self.eval(&h.hold.along, when) {
                Some(f) => places::along(line, f[0]),
                None => {
                    let here = onto.inverse().map(|back| apply(back, self.free(i, when)));
                    here.map_or(line[0], |p| places::nearest(line, p))
                }
            },
        };
        apply(onto, at)
    }

    /// Where the other hand has what this one has too.
    fn others(&self, i: usize, when: When) -> Option<P> {
        let other = self.holds[i].slides.as_ref()?;
        let onto = self.across(i, when).mul(product(&other.steps, &self.fmt, when));
        Some(apply(onto, other.at.at(when)))
    }

    /// How far (0..1) from where the other hand has it to its own place on it a
    /// hand gets, and how much it has it: not when it doesn't even get to where
    /// the other one is.
    fn slid(&self, i: usize, when: When) -> (f64, f64) {
        let (Moves::Limb { rig, top, chain, .. }, Some(from)) = (&self.moves, self.others(i, when)) else {
            return (1.0, 1.0);
        };
        let q = self.own_place(i, when);
        let (at, [long, most]) = rig.shoulder(*top, local(chain, when.t));
        let long = long.max(1e-9);
        let off = |p: P| (p[0] - at[0]).hypot(p[1] - at[1]);
        let ease = |x: f64| {
            let x = x.clamp(0.0, 1.0);
            x * x * (3.0 - 2.0 * x)
        };
        // (It stretches out after what is ahead of it, not across its body to
        // what the other hand has down by its side.)
        let has = off(from);
        let ahead = ease((0.94 - (from[1] - at[1]) / has.max(1e-9)) / 0.2);
        let other = ease(((1.1 + 0.6 * ahead) * long - has) / ((0.12 + 0.23 * ahead) * long));
        let much = other.max(ease((1.22 * long - off(q)) / (0.12 * long)));
        let far = |f: f64| off(mixed(from, q, f)) - 1.1 * most;
        if far(1.0) <= 0.0 {
            return (1.0, much);
        }
        // (Out of reach where it ends, leaning a little, and in reach somewhere
        // before, or nowhere.)
        let (mut a, mut b) = (0.0, 1.0);
        for _ in 0..24 {
            let f = 0.5 * (a + b);
            if far(f) <= 0.0 { a = f } else { b = f }
        }
        (a, much)
    }

    /// How large hold `i` has what it moves. It has the size it was taken
    /// at, and from then on grows and shrinks with where it is stuck: a
    /// nearer layer under a closing camera, a figure walking away.
    fn size(&self, i: usize, when: When) -> f64 {
        let there = |when| self.across(i, when).det().abs().sqrt();
        let fit = self.holds[i].fit();
        if self.holds[i].hold.size || fit.is_some() {
            return self.onto(i, when).det().abs().sqrt() * fit.unwrap_or(1.0);
        }
        let base = kept(&self.holds[i].size, || {
            let from = self.spans[i].from;
            let when = When::at(film_time(&self.list, if from.is_finite() { from } else { 0.0 }));
            // (As large as the hold before it, or its end, left it.)
            let before = (0..i)
                .rev()
                .find(|k| self.spans[*k].from < from)
                .filter(|k| self.spans[*k].then == Then::Stay && self.holds[*k].hold.size == self.holds[i].hold.size);
            let was = before.map_or(1.0, |k| {
                let until = self.spans[k].until.min(from);
                let end = When::at(film_time(&self.list, until));
                self.size(k, end) * self.since(k, end, when).det().abs().sqrt()
            });
            match there(when) {
                s if s > 1e-4 => was / s,
                _ => was,
            }
        });
        base * there(when)
    }

    /// How a thing that hold `i` let go at one moment has moved by another:
    /// not with what held it, but it stays at the depth it was left at.
    fn since(&self, i: usize, from: When, to: When) -> Affine {
        let there = |when| {
            let b = &self.holds[i].beside[self.way(when)];
            let mine = product(&b.mine, &self.fmt, when);
            let theirs = product(&b.theirs[..b.depth], &self.fmt, when);
            Some(mine.inverse()?.mul(theirs))
        };
        if self.holds[i].beside.iter().all(|b| b.depth == 0) {
            return Affine::IDENTITY;
        }
        let back = there(from).and_then(|m| m.inverse());
        back.zip(there(to))
            .map_or(Affine::IDENTITY, |(back, there)| there.mul(back))
    }

    /// Whether hold `i` turns what it moves.
    fn turns(&self, i: usize) -> bool {
        let h = &self.holds[i];
        match &h.hold.turn {
            Some(t) => *t != Turn::No,
            None => h.to.angle.is_some() && h.by.angle.is_some(),
        }
    }

    /// Where hold `i` has a drawing, as a transform over it.
    fn put(&self, i: usize, when: When) -> Affine {
        let h = &self.holds[i];
        let own = product(&h.by.steps, &self.fmt, when);
        let mut turn = Affine::IDENTITY;
        if self.turns(i) {
            let extra = match &h.hold.turn {
                Some(Turn::With(d)) => d.eval(local(&self.list, when.t)).and_then(|v| v.first().copied()),
                _ => None,
            };
            let way = |m: Affine, deg: f64| {
                let (s, c) = deg.to_radians().sin_cos();
                let d = apply(turns(m), [c, s]);
                d[1].atan2(d[0])
            };
            // As if it were drawn on it: turned, and mirrored, with it.
            let onto = self.onto(i, when);
            // (Kept upright: as the figure is, not as its hand is.)
            if let (Some(tips), Some(by)) = (&h.upright, h.by.angle)
                && let Some(figure) = self.figure(i, when)
            {
                let (to, from) = ((by + tips.at(when.t)).to_radians(), way(own, by));
                let s = match h.hold.size {
                    true => h.fit().unwrap_or(1.0),
                    false => self.size(i, when) / figure.det().abs().sqrt().max(1e-9),
                };
                let on_it = turns(figure).mul(Affine::rotate(to - from));
                return self.at_spot(i, when, own, on_it.mul(Affine::scale(s, s)));
            }
            let extra = (extra.unwrap_or(0.0) + h.aside).to_radians();
            if h.hold.size {
                // And stretched as that is.
                let (to, from) = match h.to.angle.zip(h.by.angle) {
                    Some((to, by)) => (to.to_radians(), way(own, by)),
                    None => (0.0, 0.0),
                };
                let fit = h.fit().unwrap_or(1.0);
                let on_it = turns(onto).mul(Affine::rotate(to + extra - from));
                return self.at_spot(i, when, own, on_it.mul(Affine::scale(fit, fit)));
            }
            let flip = if onto.det() < 0.0 { -1.0 } else { 1.0 };
            let (to, from) = match h.to.angle.zip(h.by.angle) {
                Some((to, by)) => (way(onto, to), way(own, by)),
                None => (way(onto, 0.0), 0.0),
            };
            turn = Affine::rotate(to + flip * extra)
                .mul(Affine::scale(1.0, flip))
                .mul(Affine::rotate(-from));
        }
        let s = self.size(i, when);
        self.at_spot(i, when, own, turn.mul(Affine::scale(s, s)))
    }

    /// A drawing turned (and stretched) by `turn`, with its stuck point where
    /// hold `i` puts it. `own`: how it moves by itself.
    fn at_spot(&self, i: usize, when: When, own: Affine, turn: Affine) -> Affine {
        let q = self.spot(i, when);
        let by = apply(own, self.holds[i].by.at.at(when));
        Affine::translate(q[0], q[1])
            .mul(turn)
            .mul(Affine::translate(-by[0], -by[1]))
    }

    /// The transform over a drawing that puts it where it stands.
    fn drawn(&self, s: Stand, when: When) -> Affine {
        let i = match s {
            Stand::Free => return Affine::IDENTITY,
            Stand::On(i) => return self.put(i, when),
            Stand::Left(i) => i,
        };
        // It stays there, whatever moves there by.
        let left = kept(&self.holds[i].left, || self.let_go(i));
        let by = {
            let end = self.end(i);
            apply(
                product(&self.holds[i].by.steps, &self.fmt, end),
                self.holds[i].by.at.at(end),
            )
        };
        let moved = self.since(i, self.end(i), when);
        if self.turns(i) {
            return moved.mul(left);
        }
        let (was, q) = (apply(left, by), apply(moved.mul(left), by));
        let s = moved.det().abs().sqrt();
        Affine::translate(q[0], q[1])
            .mul(Affine::scale(s, s))
            .mul(Affine::translate(-was[0], -was[1]))
            .mul(left)
    }

    /// Where hold `i` lets go.
    fn let_go(&self, i: usize) -> Affine {
        let end = self.end(i);
        match self.moves {
            Moves::Drawing => self.put(i, end),
            _ => {
                let q = self.spot(i, end);
                Affine::translate(q[0], q[1])
            }
        }
    }

    /// A point and how much it counts: where a limb or a param is to be.
    fn point(&self, s: Stand, when: When, at: f64) -> Option<(P, f64)> {
        match s {
            Stand::Free => {
                let own = self.own.as_ref()?;
                let v = own.0.eval(at)?;
                Some(([*v.first()?, *v.get(1)?], much(own, at)))
            }
            Stand::On(i) => Some(self.taken(i, when)),
            Stand::Left(i) => {
                let left = kept(&self.holds[i].left, || self.let_go(i));
                let had = kept(&self.holds[i].had, || self.taken(i, self.end(i)).1);
                let moved = self.since(i, self.end(i), when);
                Some((apply(moved.mul(left), [0.0; 2]), had))
            }
        }
    }

    /// The numbers at `t` on the clock of what reads them.
    pub fn at(&self, t: f64) -> Vec<f64> {
        let when = self.when(t);
        let now = self.now(when);
        match &self.moves {
            Moves::Drawing => numbers(self.moved(now, when)),
            Moves::Limb { .. } => {
                let (p, much, s) = self.reach(&now, when, t);
                let (from, to) = (self.leans(now.from), self.leans(now.to));
                vec![p[0], p[1], much, from + (to - from) * s]
            }
            Moves::Param => self.value(now, when, t).to_vec(),
            Moves::Gaze { amount } => {
                let (p, much, _) = self.reach(&now, when, t);
                let told = amount.as_ref().and_then(|a| a.eval(t)?.first().copied());
                vec![p[0], p[1], much * told.unwrap_or(1.0)]
            }
            Moves::Look { home, depths } => {
                let i = match (now.to, now.from) {
                    (Stand::On(i) | Stand::Left(i), _) | (_, Stand::On(i) | Stand::Left(i)) => Some(i),
                    _ => None,
                };
                let depth = i.and_then(|i| depths[i].as_ref()).map_or(1.0, |d| d.num(when));
                let p = self.value(now, when, t);
                // The middle of the frame looks at `home + depth (look - home)`
                // of a layer.
                let of = |k: usize| home[k] + (p[k] - home[k]) / if depth.abs() > 1e-6 { depth } else { 1.0 };
                vec![of(0), of(1)]
            }
        }
    }

    /// On each bone of a limb that a line names, the point that gets to where
    /// it reaches (no number: that bone doesn't count now). Apart from where
    /// that is: how far a figure bends for a hand depends on what it brings,
    /// and where a hand gets to on a long thing on how far the figure bends.
    fn brings(&self, t: f64) -> Vec<f64> {
        let Moves::Limb { rig, bones, .. } = &self.moves else {
            return Vec::new();
        };
        let when = self.when(t);
        let now = self.now(when);
        let of = |s: Stand| match s {
            Stand::Free => self.own.as_ref().map_or(0.0, |own| much(own, t)),
            Stand::On(_) | Stand::Left(_) => 1.0,
        };
        let s = share(of(now.from), of(now.to), now.u);
        let at = self.brought(rig, bones, &now, s, when, t);
        at.into_iter().flat_map(|p| p.unwrap_or([f64::NAN; 2])).collect()
    }

    /// How much (0..1) its body leans for a hand that is there: for one that
    /// let go, as much as it did then. (It doesn't begin to lean to where its
    /// own knee was.)
    fn leans(&self, s: Stand) -> f64 {
        match (s, &self.moves) {
            (Stand::Left(i), Moves::Limb { rig, top, chain, .. }) => kept(&self.holds[i].leans, || {
                let end = self.end(i);
                1.0 - rig.goes_along(*top, local(chain, end.t), || Some(self.spot(i, end)))
            }),
            _ => 1.0,
        }
    }

    /// Where something turns or reaches, how much, and how much of that is
    /// where it goes (the rest is where it comes from).
    fn reach(&self, now: &Now, when: When, t: f64) -> (P, f64, f64) {
        let (a, b) = (self.point(now.from, when, t), self.point(now.to, when, t));
        let w = |p: &Option<(P, f64)>| p.map_or(0.0, |p| p.1);
        let much = w(&a) + (w(&b) - w(&a)) * now.u;
        (self.between(a, b, now), much, share(w(&a), w(&b), now.u))
    }

    /// Between two points, on its way.
    fn between(&self, a: Option<(P, f64)>, b: Option<(P, f64)>, now: &Now) -> P {
        let p = match (a, b) {
            (Some((a, wa)), Some((b, wb))) => mixed(a, b, share(wa, wb, now.u)),
            (Some((p, _)), None) | (None, Some((p, _))) => p,
            (None, None) => [0.0; 2],
        };
        [p[0], p[1] - now.arc * 4.0 * now.u * (1.0 - now.u)]
    }

    /// The points on `bones` that get to where a limb reaches (none: the end of
    /// the limb does), `s` of the way from those of where it comes from to those
    /// of where it goes.
    fn brought(&self, rig: &Rig, bones: &[Touching], now: &Now, s: f64, when: When, t: f64) -> Vec<Option<P>> {
        let of = |stand: Stand| -> Vec<Option<P>> {
            let point = |k: &Touching| match stand {
                Stand::Free => match k.own.as_ref()?.eval(t)?.as_slice() {
                    [x, y, ..] => Some([*x, *y]),
                    _ => None,
                },
                Stand::On(i) | Stand::Left(i) => {
                    let by = &self.holds[i].by;
                    by.bone.as_ref().filter(|b| b.bone == k.bone).map(|_| by.at.at(when))
                }
            };
            bones.iter().map(point).collect()
        };
        if s <= 0.0 || s >= 1.0 || now.from == now.to {
            return of(if s <= 0.0 { now.from } else { now.to });
        }
        let (from, to) = (of(now.from), of(now.to));
        let (from, to) = (from.as_slice(), to.as_slice());
        // (Of several, the first bone's counts.)
        let first = |of: &[Option<P>]| {
            let some = (0..bones.len()).filter(|k| of[*k].is_some());
            some.min_by_key(|k| bones[*k].bone)
        };
        let (a, b) = (first(from), first(to));
        let mut out = vec![None; bones.len()];
        // Both, as points of one bone.
        if let Some(k) = b.or(a) {
            let on = bones[k].bone;
            let at = |of: &[Option<P>], i: Option<usize>| match i {
                Some(i) => carried(rig, bones[i].bone, of[i]?, on, t),
                None => end_on(rig, on, t),
            };
            let both = at(from, a).zip(at(to, b));
            out[k] = both.map(|(a, b)| mixed(a, b, s)).or(to[k]).or(from[k]);
        }
        out
    }

    fn value(&self, now: Now, when: When, t: f64) -> P {
        // A param nothing else sets is always held.
        let of = |s: Stand| {
            self.point(s, when, t).or_else(|| {
                (!self.holds.is_empty())
                    .then(|| self.point(Stand::On(0), when, t))
                    .flatten()
            })
        };
        self.between(of(now.from), of(now.to), &now)
    }

    /// The transform over a drawing.
    fn moved(&self, now: Now, when: When) -> Affine {
        let b = self.drawn(now.to, when);
        if now.from == now.to || now.u >= 1.0 {
            return self.eased(now.to, when, b);
        }
        let a = self.drawn(now.from, when);
        let i = match (now.to, now.from) {
            (Stand::On(i) | Stand::Left(i), _) | (_, Stand::On(i) | Stand::Left(i)) => i,
            _ => return b,
        };
        // Its point goes straight there (or over the top), turning as it does.
        let q = self.free(i, when);
        let (pa, pb) = (apply(a, q), apply(b, q));
        let p = self.between(Some((pa, 1.0)), Some((pb, 1.0)), &now);
        let turn = turned_between(turns(a), turns(b), now.u);
        Affine::translate(p[0], p[1])
            .mul(turn)
            .mul(Affine::translate(-q[0], -q[1]))
    }

    /// A thing a hand takes or leaves at once, turned some of the way from how
    /// it was, or to how it will be: `m` is how the hand has it.
    fn eased(&self, s: Stand, when: When, m: Affine) -> Affine {
        let Stand::On(i) = s else { return m };
        if !self.holds[i].eases {
            return m;
        }
        let (t, span) = (local(&self.list, when.t), self.spans[i]);
        let film = |t: f64| film_time(&self.list, t);
        let mix = |other: Stand, u: f64| {
            if other == s || u >= 1.0 {
                return None;
            }
            let q = self.free(i, when);
            let p = apply(m, q);
            let u = u.max(0.0);
            let turn = turned_between(turns(self.drawn(other, when)), turns(m), u * u * (3.0 - 2.0 * u));
            let back = Affine::translate(-q[0], -q[1]);
            Some(Affine::translate(p[0], p[1]).mul(turn).mul(back))
        };
        let since = (t - span.from) / TURNS;
        let left = (span.until - t) / TURNS;
        let taken = || mix(self.now(When::just_before(film(span.from))).to, since);
        let let_go = || mix(self.now(When::at(film(span.until))).to, left);
        let some = match since < left {
            true => (since < 1.0).then(taken),
            false => (left < 1.0).then(let_go),
        };
        some.flatten().unwrap_or(m)
    }

    /// How far along the line that hold `i` leads to the place nearest to `p`
    /// is, `p` in what is moved is in.
    fn nearest_along(&self, i: usize, when: When, p: P) -> f64 {
        let line = self.holds.get(i).and_then(|h| h.to.line.as_ref());
        let back = line.and_then(|line| Some((line, self.onto(i, when).inverse()?)));
        back.map_or(0.0, |(line, back)| places::nearest_along(line, apply(back, p)))
    }

    /// Whether its numbers ever change.
    pub fn changes(&self) -> bool {
        match self.holds.as_slice() {
            [h] => {
                self.spans[0]
                    != Span {
                        arc: self.spans[0].arc,
                        ..Span::ALWAYS
                    }
                    || h.changes()
            }
            _ => true,
        }
    }

    /// Which hold counts at a moment.
    pub fn holding(&self, when: When) -> Stand {
        self.now(when).to
    }

    /// The hold that has a thing in a slot of a figure at a moment: there,
    /// not on its way.
    fn in_slot(&self, when: When) -> Option<usize> {
        let now = self.now(when);
        match now.to {
            Stand::On(i) if self.holds[i].slot && (now.from == now.to || now.u >= 1.0) => Some(i),
            _ => None,
        }
    }

    /// The px the figure that hold `i` sticks something to is drawn in, in
    /// what is moved is in.
    fn figure(&self, i: usize, when: When) -> Option<Affine> {
        let (Step::Bone { rig, chain, .. }, over) = self.holds[i].to.steps.split_last()? else {
            return None;
        };
        let root = Affine(rig.root_at(local(chain, when.t)));
        Some(self.across(i, when).mul(product(over, &self.fmt, when)).mul(root))
    }

    /// Where a thing is in the figure that has it by hold `i`: the transform
    /// over it, in the px that figure is drawn in.
    fn within(&self, i: usize, when: When) -> Affine {
        match self.figure(i, when).and_then(|f| f.inverse()) {
            Some(back) => back.mul(self.moved(self.now(when), when)),
            None => Affine::scale(0.0, 0.0),
        }
    }
}

/// How far along a line (a table's top) the place a figure's hand gets to
/// most easily is, as it goes there: there it puts things down, and there they
/// stay. (Or that of a bench right behind it, to sit down on.)
pub(crate) struct Handy {
    /// The figure's param for where that is.
    pub cell: Arc<Cell>,
    pub rig: Arc<Rig>,
    /// The name of what it does.
    pub act: String,
    /// The figure's clock, and the moment of the film.
    pub chain: Vec<Timing>,
    pub film: f64,
    pub kept: OnceLock<f64>,
}

impl Motion for Handy {
    fn at(&self, _: f64) -> Vec<f64> {
        let Some(s) = self.cell.known() else {
            return vec![0.5];
        };
        let near = || {
            let p = self.rig.handy(&self.act, local(&self.chain, self.film));
            p.map_or(0.5, |p| s.nearest_along(0, When::at(self.film), p))
        };
        vec![kept(&self.kept, near)]
    }
}

/// Where a thing that slots of figures show is drawn: in the one hold `slot`
/// is stuck to, or (none) in its own place, at no size while it is not there.
struct Shown {
    cell: Arc<Cell>,
    slot: Option<usize>,
}

impl Motion for Shown {
    fn at(&self, t: f64) -> Vec<f64> {
        let Some(s) = self.cell.known() else {
            return self.cell.rest.clone();
        };
        let when = s.when(t);
        match (self.slot, s.in_slot(when)) {
            (None, None) => s.at(t),
            (Some(i), Some(k)) if i == k => numbers(s.within(i, when)),
            _ => numbers(Affine::scale(0.0, 0.0)),
        }
    }

    fn rest(&self, _: f64) -> Vec<f64> {
        self.cell.rest.clone()
    }

    fn name(&self) -> &str {
        &self.cell.name
    }
}

/// How far what has a thing turns it: degrees clockwise in the picture, as it
/// is drawn before it is mirrored.
pub(crate) struct Turned {
    /// The numbers of the transform over it, on the film's clock.
    pub numbers: Arc<Shared>,
    /// The clock of who asks.
    pub chain: Vec<Timing>,
}

impl Turned {
    fn of(v: &[f64]) -> f64 {
        let &[_, _, turn, skew, sx, sy] = v else { return 0.0 };
        let m = Affine::rotate(turn.to_radians())
            .mul(Affine::skew_x(skew.to_radians()))
            .mul(Affine::scale(sx, sy));
        // (Where the picture's down is in what it draws.)
        let Some(back) = m.inverse() else { return 0.0 };
        let (x, y) = back.apply(0.0, 1.0);
        x.atan2(y).to_degrees()
    }
}

impl Motion for Turned {
    fn at(&self, t: f64) -> Vec<f64> {
        vec![Turned::of(&self.numbers.at(film_time(&self.chain, t)))]
    }

    fn rest(&self, _: f64) -> Vec<f64> {
        vec![0.0]
    }
}

/// The params of a transform over a thing that slots show: in slot `slot`, or
/// in its own place.
pub(crate) fn shown(cell: &Arc<Cell>, slot: Option<usize>) -> Vec<(String, Param)> {
    let motion = Shown {
        cell: cell.clone(),
        slot,
    };
    let still = cell.solved.get().is_some_and(|s| !s.changes());
    let of = |from: usize, len: usize, numbers: &Numbered| match numbers {
        Numbered::Still(v) if len == 1 => Param::Number(v[from]),
        Numbered::Still(v) => Param::Vector(v[from..from + len].to_vec()),
        Numbered::Moving(of) => Param::Computed(Computed {
            of: of.clone(),
            from,
            len,
        }),
    };
    let numbers = match still {
        true => Numbered::Still(motion.at(0.0)),
        false => Numbered::Moving(Shared::new(motion)),
    };
    let all = [("position", 0, 2), ("rotation", 2, 1), ("skew", 3, 1), ("scale", 4, 2)];
    let params = all.map(|(name, from, len)| (name.to_string(), of(from, len, &numbers)));
    let anchor = ("anchor".to_string(), Param::Vector(vec![0.0, 0.0]));
    params.into_iter().chain([anchor]).collect()
}

/// Numbers that are what they are, or worked out.
enum Numbered {
    Still(Vec<f64>),
    Moving(Arc<Shared>),
}

/// From one turn (and stretch) to another.
fn turned_between(a: Affine, b: Affine, u: f64) -> Affine {
    let (a, b) = (numbers(a), numbers(b));
    let turn = (b[2] - a[2] + 180.0).rem_euclid(360.0) - 180.0;
    let size = |x: f64, y: f64| match x * y > 0.0 {
        true => x * (y / x).powf(u),
        false => x + (y - x) * u,
    };
    Affine::rotate((a[2] + turn * u).to_radians())
        .mul(Affine::skew_x((a[3] + (b[3] - a[3]) * u).to_radians()))
        .mul(Affine::scale(size(a[4], b[4]), size(a[5], b[5])))
}

/// A transform as a `transform` node says it, about (0, 0): its place, its
/// rotation and skew (degrees), and its scale.
pub(crate) fn numbers(m: Affine) -> Vec<f64> {
    let [a, b, c, d, e, f] = m.0;
    let sx = a.hypot(b);
    let (cos, sin) = if sx > 1e-12 { (a / sx, b / sx) } else { (1.0, 0.0) };
    let (x, sy) = (cos * c + sin * d, cos * d - sin * c);
    let skew = if sy.abs() > 1e-12 { (x / sy).atan() } else { 0.0 };
    vec![e, f, sin.atan2(cos).to_degrees(), skew.to_degrees(), sx, sy]
}

/// Numbers holds give, known once the film is laid out.
pub(crate) struct Cell {
    /// What messages call it.
    pub name: String,
    pub solved: OnceLock<Solved>,
    /// Set once the film is laid out: from then on, what isn't solved stays as
    /// it is without holds.
    pub laid: OnceLock<()>,
    /// What it is until then.
    rest: Vec<f64>,
    /// A gaze: in a ring, it gives way.
    gaze: bool,
}

impl Cell {
    /// What holds give, if any do. (While the film is still being laid out,
    /// that isn't known.)
    fn known(&self) -> Option<&Solved> {
        let solved = self.solved.get();
        if solved.is_none() && self.laid.get().is_none() {
            guessed();
        }
        solved
    }
}

struct Late(Arc<Cell>);

impl Motion for Late {
    fn at(&self, t: f64) -> Vec<f64> {
        match self.0.known() {
            Some(s) => s.at(t),
            None => self.0.rest.clone(),
        }
    }

    fn rest(&self, _: f64) -> Vec<f64> {
        match self.0.solved.get() {
            Some(s) => s.moves.rest(),
            None => self.0.rest.clone(),
        }
    }

    fn gives_way(&self) -> bool {
        self.0.gaze
    }

    fn name(&self) -> &str {
        &self.0.name
    }
}

/// [`Solved::brings`] of what holds move.
struct Brought(Arc<Cell>);

impl Motion for Brought {
    fn at(&self, t: f64) -> Vec<f64> {
        self.0.known().map_or_else(Vec::new, |s| s.brings(t))
    }
}

/// Numbers to be, and the params that are them.
pub(crate) struct Numbers {
    pub cell: Arc<Cell>,
    pub shared: Arc<Shared>,
    brought: Arc<Shared>,
}

impl Numbers {
    pub fn new(name: &str, rest: Vec<f64>, gaze: bool) -> Numbers {
        let cell = Arc::new(Cell {
            name: name.to_string(),
            solved: OnceLock::new(),
            laid: OnceLock::new(),
            rest,
            gaze,
        });
        Numbers {
            shared: Shared::new(Late(cell.clone())),
            brought: Shared::new(Brought(cell.clone())),
            cell,
        }
    }

    pub fn param(&self, from: usize, len: usize) -> Param {
        Param::Computed(Computed {
            of: self.shared.clone(),
            from,
            len,
        })
    }

    /// The point on the `k`th bone of a limb that gets to where it reaches.
    pub fn brought(&self, k: usize) -> Param {
        Param::Computed(Computed {
            of: self.brought.clone(),
            from: 2 * k,
            len: 2,
        })
    }
}

/// A place: a point with nothing over it.
pub(crate) fn place(p: &Param, clock: &[Timing]) -> Point {
    Point {
        steps: Vec::new(),
        at: Spot::new(p, clock),
        angle: None,
        line: None,
        bone: None,
        size: None,
    }
}

/// Stuck to a place: nothing is between.
pub(crate) fn here(shared: Vec<Step>) -> Beside {
    Beside {
        shared,
        mine: Vec::new(),
        theirs: Vec::new(),
        depth: 0,
        way: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn any_transform_is_a_transform_node() {
        let fmt = Format {
            width: 1920,
            height: 1080,
            fps: 30.0,
            duration: 1.0,
            motion_blur: None,
        };
        for m in [
            Affine([1.0, 0.0, 0.0, 1.0, 30.0, -20.0]),
            Affine([0.5, 0.2, -0.3, 1.4, 3.0, 4.0]),
            Affine([-1.2, 0.0, 0.4, 0.7, 0.0, 9.0]),
            Affine([0.0, 2.0, 2.0, 0.0, 1.0, 1.0]),
            Affine([0.0, -1.0, 1.0, 0.3, 5.0, 5.0]),
        ] {
            let v = numbers(m);
            let pair = |k: usize| Param::Vector(vec![v[k], v[k + 1]]);
            let n = crate::looks::node(
                "transform",
                [
                    ("anchor", Param::Vector(vec![0.0, 0.0])),
                    ("position", pair(0)),
                    ("rotation", Param::Number(v[2])),
                    ("skew", Param::Number(v[3])),
                    ("scale", pair(4)),
                ],
                [],
            );
            let back = crate::ops::transform_affine(&n, &fmt, 0.0);
            for k in 0..6 {
                assert!((back.0[k] - m.0[k]).abs() < 1e-9, "{:?} {:?}", back.0, m.0);
            }
        }
        // Half way between two turns is half the turn.
        let half = numbers(turned_between(Affine::rotate(3.0), Affine::rotate(-3.0), 0.5));
        assert!((half[2].abs() - 180.0).abs() < 1e-6, "{half:?}");
    }
}
