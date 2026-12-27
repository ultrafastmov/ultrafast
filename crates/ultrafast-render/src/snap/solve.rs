//! What holds work out at a moment. Everything here is plain numbers: which
//! hold counts, then transforms multiplied in a known order.

use super::hands::Tips;
use super::held::Closes;
use super::places::{self, Beside, P, Point, Spot, Step, When, apply, film_time, local, product, turns};
use crate::ops::Affine;
use std::sync::{Arc, OnceLock, Weak};
use ultrafast_graph::computed::{Known, Motion, Shared, guessed};
use ultrafast_graph::rig::Rig;
use ultrafast_graph::snap::{self, EARLY, Hold, Now, Span, Stand, Then, Turn};
use ultrafast_graph::{Computed, Format, NodeId, Param, Timing, used};

/// Seconds an arm or leg takes to get to what it is told to hold, and to let
/// go, when its hold doesn't say.
const LIMB: f64 = 0.3;

/// Which of a limb's numbers is how much it reaches.
pub(super) const REACHES: usize = 2;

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

/// Seconds in which a thing turns to how a hand has it, and from that: where
/// who takes it stands, and where that one has bent down for it.
const TURNS: (f64, f64) = (0.28, 0.8);
/// The least of that for what turns far: it lay there, or turns round.
const TURNS_FAR: f64 = 0.45;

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
    /// What the film shows it by alone, the innermost first (a fade): that goes
    /// there with it.
    pub looks: Vec<NodeId>,
    /// How the hand that has it closes on it, when that says so; and whether it is
    /// in its slot by that already before it is taken, and still after it is let go.
    pub closes: Option<Closes>,
    pub nearby: [bool; 2],
    /// Degrees what is stuck is turned there besides (a pen, along the
    /// fingers).
    pub aside: f64,
    /// A hand has it by its grip: what it doesn't take or leave as it is to be
    /// held turns as it does.
    pub eases: bool,
    /// How a hand turns it from upright.
    pub tips: Option<Tips>,
    /// It is kept so there, whatever the hand does; else only where the hand
    /// brings it.
    pub upright: bool,
    /// Where the other hand has it: this one's place is on the way there when
    /// its own is out of reach.
    pub slides: Option<Point>,
    /// The other hand (its bone), when what both have slips in that: a staff
    /// that stands on the ground. This one keeps its distance to it.
    pub first: Option<usize>,
    /// The foot of a thing a hand has by its grip.
    pub foot: Option<Point>,
    /// The other end of a stick.
    pub end: Option<Point>,
    /// It stands on the ground, or is above it: a staff.
    pub stands: bool,
    /// And who has it walks with it: a stick.
    pub walks: bool,
    /// What the hand takes it with, when it is had elsewhere on that arm (a
    /// shield, not in the palm): from there it goes to its place, and back to be
    /// left.
    pub palm: Option<Point>,
    /// How a flat thing is turned to who has it so: its setting `side`.
    pub side: f64,
    /// It is had by its grip.
    pub gripped: bool,
    /// It is in a slot that is for it: a hat on a head, by its `head`.
    pub worn: bool,
    /// What it has stays the way round it was: a bag that is passed on, a cup that
    /// is put down.
    pub keeps: bool,
    /// What has a handle at its side has it drawn at its right: that is to the hand.
    pub ahead: Option<bool>,
    /// It has it by its foot: that stands there.
    pub on_foot: bool,
    /// Whether that is seen mirrored from when it is taken.
    mirrored: Known<bool>,
    /// Whether it has that the other way round than it would by itself.
    other: Known<bool>,
    /// Where it has what it moves when it lets go.
    left: Known<Affine>,
    /// How much (0..1) a hand had it then.
    had: Known<f64>,
    /// What [`Solved::slid`] says of the moment it takes it.
    taken: Known<(f64, f64)>,
    /// Seconds in which it turns to how a hand has it, from when that takes
    /// it, and from that until it is left.
    turning: [Known<f64>; 2],
    /// How it is turned at the end of the one, and as the other begins, in
    /// the figure that has it.
    turned: [Known<Affine>; 2],
    /// How much (0..1) a body leans for its hand there then.
    leans: Known<f64>,
    /// What is drawn at the size it had when it was taken: that size, over
    /// the size of where it is stuck then.
    size: Known<f64>,
    /// What is made to fit has the scale of who has it by hand, too.
    scaled: Known<bool>,
}

impl Held {
    pub fn new(hold: Hold, beside: Vec<Beside>, to: Point, by: Point) -> Held {
        Held {
            hold,
            beside,
            to,
            by,
            slot: false,
            looks: Vec::new(),
            closes: None,
            nearby: [false; 2],
            aside: 0.0,
            gripped: false,
            worn: false,
            keeps: false,
            ahead: None,
            on_foot: false,
            eases: false,
            tips: None,
            upright: false,
            slides: None,
            first: None,
            foot: None,
            end: None,
            stands: false,
            walks: false,
            palm: None,
            side: 0.0,
            mirrored: Known::default(),
            other: Known::default(),
            left: Known::default(),
            had: Known::default(),
            taken: Known::default(),
            turning: Default::default(),
            turned: Default::default(),
            leans: Known::default(),
            size: Known::default(),
            scaled: Known::default(),
        }
    }

    /// The point of what it has that this stands on, or is stuck by.
    fn stands_on(&self) -> &Point {
        self.foot.as_ref().unwrap_or(&self.by)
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
            || self.tips.as_ref().is_some_and(Tips::moves)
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

/// The way a point that faces `by` as it is drawn does on what `own` draws,
/// upright: that may be drawn mirrored.
fn upright(own: Affine, by: f64) -> f64 {
    if own.det() < 0.0 { 180.0 - by } else { by }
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
pub(super) fn carried(rig: &Rig, from: usize, p: P, on: usize, t: f64) -> Option<P> {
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
            let v = self.slips(i, when, from, q);
            let from = [from[0] + v[0], from[1] + v[1]];
            q = [q[0] + v[0], q[1] + v[1]];
            // (On its way there it goes to where it will have it.)
            let take = self.spans[i].from;
            let (far, had) = match take.is_finite() && local(&self.list, when.t) < take {
                true => h.taken.or(|| self.slid(i, When::at(film_time(&self.list, take)))),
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
        let p = apply(onto, at);
        let Some(palm) = &h.palm else { return p };
        let Some((_, _, u)) = self.end_by(i, when) else {
            return p;
        };
        let onto = self.across(i, when).mul(product(&palm.steps, &self.fmt, when));
        mixed(apply(onto, palm.at.at(when)), p, u)
    }

    /// The moment hold `i` takes what it has, or lets it go, when that is less
    /// than [`Solved::turning`] off: who has it before that (or after it),
    /// whether it is taken there, and how much (0..1) it is had by now as it is
    /// all the time between the two.
    fn end_by(&self, i: usize, when: When) -> Option<(Stand, bool, f64)> {
        let (t, span) = (local(&self.list, when.t), self.spans[i]);
        let film = |t: f64| film_time(&self.list, t);
        let near = |by: f64, taken: bool| Some((by < TURNS.1).then(|| by / self.turning(i, taken))?.max(0.0));
        let (other, taken, u) = match (near(t - span.from, true), near(span.until - t, false)) {
            (Some(u), _) if u < 1.0 => (self.now(When::just_before(film(span.from))).to, true, u),
            (_, Some(u)) if u < 1.0 => (self.now(When::at(film(span.until))).to, false, u),
            _ => return None,
        };
        // (Little at first, near where it lay.)
        Some((other, taken, (u * u * (3.0 - 2.0 * u)).powf(1.6)))
    }

    /// Seconds in which what hold `i` has turns to that as it is taken, or from
    /// that until it is left: as long as who has it takes to come up with it, or
    /// to go down (turned with a hand on its way there, a long thing would go
    /// into the ground, or over its holder's back).
    fn turning(&self, i: usize, taken: bool) -> f64 {
        self.holds[i].turning[usize::from(!taken)].or(|| {
            let Span { from, until, .. } = self.spans[i];
            let at = film_time(&self.list, if taken { from } else { until }) - 1e-4;
            let bent = match self.holds[i].to.steps.last() {
                Some(Step::Bone { rig, bone, chain }) => rig.limb(*bone).map_or(0.0, |arm| {
                    ((1.0 - rig.trunk_down(arm, local(chain, at))) / 0.4).clamp(0.0, 1.0)
                }),
                _ => 0.0,
            };
            let least = TURNS.0 + (TURNS_FAR - TURNS.0) * self.far(i, taken);
            (least + (TURNS.1 - least) * bent).min(0.5 * (until - from))
        })
    }

    /// Whether what hold `i` has turns far for that as it is taken, or from that as
    /// it is left: 0 a little, 1 by more than 60 degrees or so.
    fn far(&self, i: usize, taken: bool) -> f64 {
        let Span { from, until, .. } = self.spans[i];
        let film = film_time(&self.list, if taken { from } else { until });
        let (when, next) = match taken {
            true => (When::at(film), When::just_before(film)),
            false => (When::just_before(film), When::at(film)),
        };
        let other = self.now(next).to;
        // (Passed on, it turns once the other hand has it.)
        if matches!(other, Stand::On(k) | Stand::Left(k) if k == i || !taken && self.holds[k].eases) {
            return 0.0;
        }
        let was = self.faced(self.by_then(other, when), when);
        let has = self.faced(Stand::On(i), when);
        if (was.det() < 0.0) != (has.det() < 0.0) {
            return 1.0;
        }
        let by = numbers(has)[2] - numbers(was)[2];
        let x = ((((by + 180.0).rem_euclid(360.0) - 180.0).abs() - 30.0) / 40.0).clamp(0.0, 1.0);
        x * x * (3.0 - 2.0 * x)
    }

    /// Where it stands by then: a hold that is over has left it. (What had it goes
    /// elsewhere, perhaps to where this is.)
    fn by_then(&self, s: Stand, when: When) -> Stand {
        match s {
            Stand::On(k) if self.spans[k].until <= local(&self.list, when.t) => Stand::Left(k),
            s => s,
        }
    }

    /// How a hand has what hold `i` moves once that is turned to it (or until it
    /// begins to turn from it): its turn, in the figure.
    fn turned(&self, i: usize, taken: bool) -> Affine {
        self.holds[i].turned[usize::from(!taken)].or(|| {
            let (Span { from, until, .. }, long) = (self.spans[i], self.turning(i, taken));
            let when = When::at(film_time(&self.list, if taken { from + long } else { until - long }));
            let back = self.figure(i, when).and_then(|f| turns(f).inverse());
            let own = product(&self.holds[i].by.steps, &self.fmt, when);
            back.unwrap_or(Affine::IDENTITY).mul(self.faces(i, when, own))
        })
    }

    /// Where the other hand has what this one has too.
    fn others(&self, i: usize, when: When) -> Option<P> {
        let other = self.holds[i].slides.as_ref()?;
        let onto = self.across(i, when).mul(product(&other.steps, &self.fmt, when));
        Some(apply(onto, other.at.at(when)))
    }

    /// How far along a staff the other hand has it from where a hand usually
    /// does (`grip`), this one's place on it being `own`.
    fn slips(&self, i: usize, when: When, grip: P, own: P) -> P {
        let (Moves::Limb { rig, chain, .. }, Some(first)) = (&self.moves, self.holds[i].first) else {
            return [0.0; 2];
        };
        let Some(palm) = rig.tip(first) else { return [0.0; 2] };
        let palm = apply(Affine(rig.bone_at(first, local(chain, when.t))), palm);
        let (x, y) = (own[0] - grip[0], own[1] - grip[1]);
        let long = x.hypot(y).max(1e-9);
        let down = ((palm[0] - grip[0]) * x + (palm[1] - grip[1]) * y) / long;
        // (Not so far as when it has nothing to do with it yet.)
        let down = down.clamp(-4.0 * long, long) / long;
        [down * x, down * y]
    }

    /// How far (0..1) from where the other hand has it to its own place on it a
    /// hand gets, and how much it has it: not when it doesn't even get to where
    /// the other one is.
    fn slid(&self, i: usize, when: When) -> (f64, f64) {
        let (Moves::Limb { rig, top, chain, .. }, Some(from)) = (&self.moves, self.others(i, when)) else {
            return (1.0, 1.0);
        };
        let q = self.own_place(i, when);
        let v = self.slips(i, when, from, q);
        let (from, q) = ([from[0] + v[0], from[1] + v[1]], [q[0] + v[0], q[1] + v[1]]);
        let (at, [long, most], down) = rig.shoulder(*top, local(chain, when.t));
        let long = long.max(1e-9);
        let off = |p: P| (p[0] - at[0]).hypot(p[1] - at[1]);
        let ease = |x: f64| {
            let x = x.clamp(0.0, 1.0);
            x * x * (3.0 - 2.0 * x)
        };
        // (It stretches out after what is ahead of it, not across its body to
        // what the other hand has down by its side: as it bends down, that is
        // ahead.)
        let has = off(from);
        let side = ((from[0] - at[0]) * down[0] + (from[1] - at[1]) * down[1]) / has.max(1e-9);
        let ahead = ease((0.94 - side) / 0.2);
        let other = ease(((1.1 + 0.6 * ahead) * long - has) / ((0.12 + 0.23 * ahead) * long));
        let much = other.max(ease((1.22 * long - off(q)) / (0.12 * long)));
        // (Out of reach where it ends, leaning a little: as far along as it
        // gets, or where that is nearest to it. As it comes into its reach by
        // the middle, it doesn't go to the end at once.)
        let far = |f: f64| off(mixed(from, q, f)) - 1.1 * most;
        let d = [q[0] - from[0], q[1] - from[1]];
        let along = (at[0] - from[0]) * d[0] + (at[1] - from[1]) * d[1];
        let near = (along / (d[0] * d[0] + d[1] * d[1]).max(1e-9)).clamp(0.0, 1.0);
        let (mut a, mut b) = (if far(1.0) <= 0.0 { 1.0 } else { near }, 1.0);
        for _ in 0..24 {
            let f = 0.5 * (a + b);
            if far(f) <= 0.0 { a = f } else { b = f }
        }
        let part = (a - near) / (1.0 - near).max(1e-9);
        (near + (a - near) * ease(3.0 * part * part), much)
    }

    /// How large hold `i` has what it moves. It has the size it was taken
    /// at, and from then on grows and shrinks with where it is stuck: a
    /// nearer layer under a closing camera, a figure walking away.
    fn size(&self, i: usize, when: When) -> f64 {
        let there = |when| self.across(i, when).det().abs().sqrt();
        let fit = self.holds[i].fit();
        if self.holds[i].hold.size || fit.is_some() {
            let on = |when| self.onto(i, when).det().abs().sqrt();
            // (A hat scaled as its wearer is was sized by hand: it is that
            // large once.)
            let own = |when| product(&self.holds[i].by.steps, &self.fmt, when).det().abs().sqrt();
            let scaled = !self.holds[i].hold.size
                && self.holds[i].scaled.or(|| {
                    let from = self.spans[i].from;
                    let when = When::at(film_time(&self.list, if from.is_finite() { from } else { 0.0 }));
                    (own(when) - on(when)).abs() < 0.02 * on(when)
                });
            let own = if scaled { own(when).max(1e-9) } else { 1.0 };
            return on(when) * fit.unwrap_or(1.0) / own;
        }
        let base = self.holds[i].size.or(|| {
            let from = self.spans[i].from;
            let when = When::at(film_time(&self.list, if from.is_finite() { from } else { 0.0 }));
            // (As large as the hold before it, or its end, left it.)
            let before = (0..i)
                .rev()
                .find(|k| self.spans[*k].from < from)
                .filter(|k| self.spans[*k].then == Then::Stay && self.holds[*k].hold.size == self.holds[i].hold.size);
            let was = before.map_or(1.0, |k| {
                let until = self.spans[k].until.min(from);
                let end = When::just_before(film_time(&self.list, until));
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
        let m = self.stood(i, when, self.hung(i, when));
        self.round(i, when).map_or(m, |round| m.mul(round))
    }

    /// The first hand to have it by its grip.
    fn taker(&self) -> Option<usize> {
        self.holds.iter().position(|h| h.eases)
    }

    /// Whether hold `i` by itself has it seen mirrored: as who or what has it is, or
    /// the other way round.
    fn mirrors(&self, i: usize, when: When) -> bool {
        let mirrored = || self.figure(i, when).unwrap_or_else(|| self.onto(i, when)).det() < 0.0;
        self.turns(i) && mirrored() != self.turned_about(i, product(&self.holds[i].by.steps, &self.fmt, when))
    }

    /// Whether who has it has it the other way round than itself: on a place that
    /// says so, and what is drawn with its handle away from that hand. `own`: how it
    /// moves by itself.
    fn turned_about(&self, i: usize, own: Affine) -> bool {
        let h = &self.holds[i];
        let away = h.ahead.is_some_and(|ahead| ahead != (own.det() < 0.0));
        places::mirrors(&h.to.steps) != away
    }

    /// Whether it stands until the first hand `k` takes it. (What is stuck by
    /// another point, or has no foot, lies where the film has it: turned round it
    /// would be beside that.)
    fn stands_till(&self, k: usize) -> bool {
        self.holds[k].foot.is_some() && self.holds[..k].iter().all(|h| h.on_foot)
    }

    /// Whether it is seen mirrored until then: it stands as that hand will have it,
    /// its handle to a figure that faces the other way too, so that it doesn't turn
    /// round as it is taken.
    fn waits_mirrored(&self, k: usize) -> bool {
        let from = self.spans[k].from;
        let taken = || self.mirrors(k, When::at(film_time(&self.list, from)));
        from.is_finite() && self.stands_till(k) && self.holds[k].mirrored.or(taken)
    }

    /// Whether hold `i` has it the other way round than it would by itself.
    ///
    /// Which way round a thing is seen is its own: that stays as it is whoever
    /// takes it, passes it on, puts it down or throws it, and only changes with who
    /// has it, when that turns round.
    fn other(&self, i: usize) -> bool {
        let Some(first) = self.taker().filter(|_| self.holds[i].keeps) else {
            return false;
        };
        self.holds[i].other.or(|| {
            let stands = self.stands_till(first);
            if i < first {
                return stands && self.waits_mirrored(first) != self.mirrors(i, self.end(i));
            }
            let from = self.spans[i].from;
            let film = film_time(&self.list, from);
            // (It stood as that hand has it, or was there from the first.)
            if !from.is_finite() || i == first && (stands || film <= 0.0) {
                return false;
            }
            self.came_mirrored(i, first, film) != self.mirrors(i, When::at(film))
        })
    }

    /// Whether it is seen mirrored just before hold `i` has it, at `film`.
    fn came_mirrored(&self, i: usize, first: usize, film: f64) -> bool {
        let when = When::just_before(film);
        let (t, frame) = (local(&self.list, when.t), local(&self.list, when.frame));
        let now = snap::now(&self.spans[..=i], t, frame, true, 0.0);
        // (On its way there it comes from where it was.)
        let was = if now.to == Stand::On(i) { now.from } else { now.to };
        match was {
            Stand::On(k) if k < i => self.mirrors(k, when) != self.other(k),
            Stand::Left(k) => self.mirrors(k, self.end(k)) != self.other(k),
            _ => self.waits_mirrored(first),
        }
    }

    /// What turns what hold `i` has round, when it has that the other way round
    /// than it would: its image in the line up through its foot, or through what a
    /// place has it by. (Its hand is where it always is.)
    pub fn round(&self, i: usize, when: When) -> Option<Affine> {
        let h = &self.holds[i];
        self.other(i).then(|| self.image(h.stands_on(), when))
    }

    /// The image of what is moved in the line up through a point of it.
    fn image(&self, p: &Point, when: When) -> Affine {
        let own = product(&p.steps, &self.fmt, when);
        let at = apply(own, p.at.at(when));
        let turn = numbers(turns(own))[2].to_radians();
        Affine::translate(at[0], at[1])
            .mul(Affine::rotate(turn))
            .mul(Affine::scale(-1.0, 1.0))
            .mul(Affine::rotate(-turn))
            .mul(Affine::translate(-at[0], -at[1]))
    }

    /// The point of it that hold `i` sticks, in what is moved: by the other side of
    /// it when that has it the other way round.
    fn stuck(&self, i: usize, when: When) -> P {
        let p = self.free(i, when);
        self.round(i, when).map_or(p, |round| apply(round, p))
    }

    /// The way the point that hold `i` sticks faces, in what is moved.
    fn line(&self, i: usize, when: When) -> Option<f64> {
        let by = &self.holds[i].by;
        let (s, c) = by.angle?.to_radians().sin_cos();
        let d = apply(turns(product(&by.steps, &self.fmt, when)), [c, s]);
        Some(d[1].atan2(d[0]))
    }

    /// The hold by which a hand of `figure` (its graph and node) has it nearest to
    /// the moment `film`.
    pub fn had_by(&self, figure: &(usize, NodeId), film: f64) -> Option<usize> {
        let t = local(&self.list, film);
        let off = |i: &usize| (self.spans[*i].from - t).max(t - self.spans[*i].until).max(0.0);
        let mine = |i: &usize| {
            let h = &self.holds[*i];
            let on = h.to.bone.as_ref().filter(|_| h.eases);
            on.is_some_and(|b| (b.graph, &b.rig_id) == (figure.0, &figure.1))
        };
        let all = (0..self.holds.len()).filter(mine);
        all.min_by(|a, b| off(a).total_cmp(&off(b)))
    }

    /// From the point a thing is left by (`left`) to the one a hand of `figure` has
    /// it by (`held`), both as it is by itself, once it is where that hand puts it
    /// nearest to the moment `film`.
    pub fn leaves(&self, figure: &(usize, NodeId), film: f64, held: P, left: P) -> P {
        let by = |held: P| [held[0] - left[0], held[1] - left[1]];
        let Some(i) = self.had_by(figure, film) else {
            return by(held);
        };
        let when = self.end(i);
        let d = by(self.round(i, when).map_or(held, |round| apply(round, held)));
        let next = Some(i + 1).filter(|k| *k < self.holds.len() && !self.holds[*k].eases);
        let round = next.and_then(|k| self.round(k, when));
        round.map_or(d, |round| apply(turns(round), d))
    }

    /// `m`, a staff in a hand, with its foot on the ground its holder stands on
    /// when that is near: the hand has it higher up or lower down then. (Not
    /// where that brings it.)
    fn stood(&self, i: usize, when: When, m: Affine) -> Affine {
        let h = &self.holds[i];
        let figure = || Some((h.foot.as_ref()?, self.figure(i, when)?));
        let Some((foot, figure)) = h.stands.then(figure).flatten() else {
            return m;
        };
        let Some(back) = figure.inverse() else { return m };
        let at = |p: &Point| apply(back.mul(m), apply(product(&p.steps, &self.fmt, when), p.at.at(when)));
        let ([x, y], [fx, fy]) = (at(&h.by), at(foot));
        let brought = h.tips.as_ref().map_or(0.0, |tips| tips.there(when.t));
        let long = (fx - x).hypot(fy - y);
        if fy <= y || long < 1e-9 {
            return m;
        }
        let off = self.strides(i, when).map_or(0.0, |[_, up]| up);
        let up = -used::slips(-fy - off, fy - y, long) * (1.0 - brought) / (fy - y).max(0.35 * long);
        // (Not out of the hand: that goes down with its end.)
        let up = self.beyond(i, when).map_or(up, |far| up.max(-far));
        let ([a, b], [ox, oy]) = (apply(figure, [-(fx - x) * up, -(fy - y) * up]), apply(figure, [0.0; 2]));
        Affine::translate(a - ox, b - oy).mul(m)
    }

    /// How far a stick goes on beyond the hand that has it, over how far it is
    /// from there to its foot: when it says where it ends.
    fn beyond(&self, i: usize, when: When) -> Option<f64> {
        let h = &self.holds[i];
        let at = |p: &Point| apply(product(&p.steps, &self.fmt, when), p.at.at(when));
        let (by, foot, end) = (at(&h.by), at(h.foot.as_ref()?), at(h.end.as_ref()?));
        let down = [foot[0] - by[0], foot[1] - by[1]];
        let on = (by[0] - end[0]) * down[0] + (by[1] - end[1]) * down[1];
        Some((on / (down[0] * down[0] + down[1] * down[1]).max(1e-9)).max(0.0))
    }

    /// Where the hand or place of hold `i` has it.
    fn hung(&self, i: usize, when: When) -> Affine {
        let own = product(&self.holds[i].by.steps, &self.fmt, when);
        self.at_spot(i, when, own, self.faces(i, when, own))
    }

    /// How that has it turned, mirrored and sized, wherever it is. `own`: how it
    /// moves by itself.
    fn faces(&self, i: usize, when: When, own: Affine) -> Affine {
        let h = &self.holds[i];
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
            let about = self.turned_about(i, own);
            // (Kept upright: as the figure is, not as its hand is. What isn't is
            // so where the hand brings it, however far a wrist turns.)
            let much = |tips: &Tips| if h.upright { 1.0 } else { tips.there(when.t) };
            let kept = h.tips.as_ref().map(|tips| (tips, much(tips))).filter(|k| k.1 > 0.0);
            let kept = kept.zip(h.by.angle).and_then(|((tips, much), by)| {
                let figure = self.figure(i, when)?;
                let side = if about { -1.0 } else { 1.0 };
                let tips = tips.at(when.t) + self.leans_over(i, when, figure);
                let (to, from) = (upright(own, by) + side * tips, way(own, by));
                let s = match h.hold.size {
                    true => h.fit().unwrap_or(1.0),
                    false => self.size(i, when) / figure.det().abs().sqrt().max(1e-9),
                };
                let on_it = (turns(figure).mul(Affine::scale(side, 1.0))).mul(Affine::rotate(to.to_radians() - from));
                Some((on_it.mul(Affine::scale(s, s)), much))
            });
            if let Some((stands, 1.0..)) = kept {
                return stands;
            }
            let there = |turn: Affine| match kept {
                Some((stands, much)) => turned_between(turn, stands, much),
                None => turn,
            };
            let extra = (extra.unwrap_or(0.0) + h.aside).to_radians();
            if h.hold.size {
                // And stretched as that is.
                // (Worn mirrored, a hat faces the other way: turned to face
                // as its place does, it would be upside down.)
                let (to, from) = match h.to.angle.zip(h.by.angle) {
                    Some((to, by)) if h.gripped => (to.to_radians(), way(own, by)),
                    Some((to, by)) => (upright(own, to).to_radians(), way(own, by)),
                    None => (0.0, 0.0),
                };
                let fit = h.fit().unwrap_or(1.0);
                let on_it = turns(onto).mul(Affine::rotate(to + extra - from));
                return there(on_it.mul(Affine::scale(fit, fit)));
            }
            let flip = if (onto.det() < 0.0) != about { -1.0 } else { 1.0 };
            let (to, from) = match h.to.angle.zip(h.by.angle) {
                Some((to, by)) => (way(onto, to), way(own, by)),
                None => (way(onto, 0.0), 0.0),
            };
            let turn = Affine::rotate(to + flip * extra)
                .mul(Affine::scale(1.0, flip))
                .mul(Affine::rotate(-from));
            let s = self.size(i, when);
            return there(turn.mul(Affine::scale(s, s)));
        }
        let s = self.size(i, when);
        Affine::scale(s, s)
    }

    /// How far ahead of the hand of hold `i` the foot of a stick is that its holder
    /// walks with, and how far off the ground, px of its figure ([`Rig::strides`]).
    fn strides(&self, i: usize, when: When) -> Option<[f64; 2]> {
        let h = &self.holds[i];
        let Some(Step::Bone { rig, bone, chain }) = h.to.steps.last().filter(|_| h.walks) else {
            return None;
        };
        let far = rig.limb(*bone).is_some_and(|arm| rig.is_far(arm));
        let brought = h.tips.as_ref().map_or(0.0, |tips| tips.there(when.t));
        let of = rig.strides(usize::from(far), local(chain, when.t))?;
        Some(of.map(|v| v * (1.0 - brought)))
    }

    /// Degrees such a stick leans in that hand, in `figure`: over its foot.
    fn leans_over(&self, i: usize, when: When, figure: Affine) -> f64 {
        // (Where its hand is is asked only for one of those.)
        let of = || {
            let [x, up] = self.strides(i, when)?;
            let high = -apply(figure.inverse()?, self.spot(i, when))[1] - up;
            (high > x.abs()).then(|| -x.atan2(high).to_degrees())
        };
        of().unwrap_or(0.0)
    }

    /// How far below the hand of `arm` (its figure's graph and node, and its
    /// top bone) what that has by its grip ends, in the px the figure is drawn
    /// in, by the hold nearest to the moment `film`; of a stick that ends just
    /// above the hand, how long it is below it, too, and above it, and whether its
    /// holder walks with it (1). And how far off that hold is, seconds.
    fn hangs(&self, arm: &(usize, NodeId, usize), film: f64) -> Option<(f64, [f64; 4])> {
        let t = local(&self.list, film);
        let off = |s: &Span| (s.from - t).max(t - s.until).max(0.0);
        let mine = |i: &usize| {
            let h = &self.holds[*i];
            let on = h.to.bone.as_ref().filter(|b| (b.graph, &b.rig_id) == (arm.0, &arm.1));
            let Some(Step::Bone { rig, .. }) = h.to.steps.last() else {
                return false;
            };
            h.eases && on.is_some_and(|b| rig.limb(b.bone) == Some(arm.2))
        };
        let i = (0..self.holds.len())
            .filter(mine)
            .min_by(|a, b| off(&self.spans[*a]).total_cmp(&off(&self.spans[*b])))?;
        let (h, span) = (&self.holds[i], &self.spans[i]);
        let when = match off(span) > 0.0 {
            true if t < span.from => When::at(film_time(&self.list, span.from)),
            true => self.end(i),
            false => When::at(film),
        };
        let at = |p: &Point| apply(product(&p.steps, &self.fmt, when), p.at.at(when));
        let (by, foot) = (at(&h.by), at(h.foot.as_ref()?));
        // As it stands there. (What is made to fit is as large as that says:
        // its hand's size waits for where the arm is.)
        let figure = self.figure(i, when)?;
        let own = turns(product(&h.by.steps, &self.fmt, when));
        let turn = match h.by.angle.zip(h.tips.as_ref()) {
            Some((by, tips)) => {
                let [x, y] = apply(own, [by.to_radians().cos(), by.to_radians().sin()]);
                (upright(own, by) + tips.at(when.t)).to_radians() - y.atan2(x)
            }
            None => 0.0,
        };
        let s = match (h.hold.size, h.fit()) {
            (true, fit) => fit.unwrap_or(1.0),
            (false, Some(fit)) => fit,
            (false, None) => self.size(i, when) / figure.det().abs().sqrt().max(1e-9),
        };
        let below = [foot[0] - by[0], foot[1] - by[1]];
        let down = s * apply(Affine::rotate(turn), below)[1];
        let all = match h.stands {
            true => {
                let long = s * below[0].hypot(below[1]);
                let beyond = self.beyond(i, when).or(h.walks.then_some(0.0))?;
                [down, long, beyond * long, f64::from(u8::from(h.walks))]
            }
            false => [down.max(0.0), 0.0, 0.0, 0.0],
        };
        Some((off(span), all))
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
            Stand::Free => return self.lies(when),
            Stand::On(i) => return self.put(i, when),
            Stand::Left(i) => i,
        };
        // It stays there, whatever moves there by.
        let left = self.holds[i].left.or(|| self.let_go(i));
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

    /// How it is turned, mirrored and sized there, wherever that is.
    fn faced(&self, s: Stand, when: When) -> Affine {
        let (i, at) = match s {
            Stand::Free => return turns(self.lies(when)),
            Stand::On(i) => (i, when),
            Stand::Left(i) => (i, self.end(i)),
        };
        let own = product(&self.holds[i].by.steps, &self.fmt, at);
        let round = self.round(i, at).map_or(Affine::IDENTITY, turns);
        turns(self.since(i, at, when)).mul(self.faces(i, at, own)).mul(round)
    }

    /// The transform over a drawing nothing has yet.
    fn lies(&self, when: When) -> Affine {
        let first = self.taker().filter(|k| self.waits_mirrored(*k));
        first.map_or(Affine::IDENTITY, |k| self.image(self.holds[k].stands_on(), when))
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
                let left = self.holds[i].left.or(|| self.let_go(i));
                let had = self.holds[i].had.or(|| self.taken(i, self.end(i)).1);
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
            (Stand::Left(i), Moves::Limb { rig, top, chain, .. }) => self.holds[i].leans.or(|| {
                let end = self.end(i);
                1.0 - rig.goes_along(*top, local(chain, end.t), || Some(self.spot(i, end)))
            }),
            _ => 1.0,
        }
    }

    /// How much a limb reaches at `t` by when its holds are, wherever that is and
    /// however near it gets.
    pub fn reaches(&self, t: f64) -> Option<f64> {
        let Moves::Limb { .. } = self.moves else { return None };
        let now = self.now(self.when(t));
        let of = |s: Stand| match s {
            Stand::Free => self.own.as_ref().map_or(0.0, |own| much(own, t)),
            Stand::On(_) | Stand::Left(_) => 1.0,
        };
        let (from, to) = (of(now.from), of(now.to));
        Some(from + (to - from) * now.u)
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
        let q = self.stuck(i, when);
        let (pa, pb) = (apply(a, q), apply(b, q));
        let p = self.between(Some((pa, 1.0)), Some((pb, 1.0)), &now);
        let turn = turned_round(turns(a), turns(b), now.u, || self.line(i, when));
        Affine::translate(p[0], p[1])
            .mul(turn)
            .mul(Affine::translate(-q[0], -q[1]))
    }

    /// The transform over a drawing in the picture what has it is in: what a
    /// figure is given is turned and mirrored with that, too.
    fn seen(&self, t: f64) -> Affine {
        let when = self.when(t);
        let now = self.now(when);
        let i = match now.to {
            Stand::On(i) | Stand::Left(i) => i,
            Stand::Free => 0,
        };
        let m = self.moved(now, when);
        let there = self.holds.get(i).and_then(|_| self.across(i, when).inverse());
        there.map_or(m, |there| there.mul(m))
    }

    /// How a flat thing is turned to who has it: it turns as [`Solved::eased`]
    /// has it turn.
    fn side(&self, t: f64) -> f64 {
        let when = self.when(t);
        // (As the hand has it, or where that brings it.)
        let on = |k: usize| {
            let h = &self.holds[k];
            h.tips.as_ref().map_or(h.side, |tips| tips.side(h.side, when.t))
        };
        let Stand::On(i) = self.now(when).to else { return 0.0 };
        let is = on(i);
        let ends = Some(i).filter(|i| self.holds[*i].eases);
        let Some((other, taken, u)) = ends.and_then(|i| self.end_by(i, when)) else {
            return is;
        };
        // (Passed on, it turns once the other hand has it.)
        let from = match other {
            Stand::On(k) if !taken && self.holds[k].eases => is,
            Stand::On(k) => on(k),
            _ => 0.0,
        };
        from + (is - from) * u
    }

    /// A thing a hand takes or leaves at once, turned some of the way from how
    /// it was, or to how it will be: `m` is how the hand has it.
    fn eased(&self, s: Stand, when: When, m: Affine) -> Affine {
        let Stand::On(i) = s else { return m };
        let Some((other, taken, u)) = self.holds[i].eases.then(|| self.end_by(i, when)).flatten() else {
            return m;
        };
        // (Passed on, it turns once the other hand has it.)
        if other == s || matches!(other, Stand::On(k) if !taken && self.holds[k].eases) {
            return m;
        }
        // (A staff that lies there comes up as it is, and stands on the ground
        // once it is upright.)
        let m = self.hung(i, when);
        let q = self.free(i, when);
        let p = apply(m, q);
        let figure = self.figure(i, when).map_or(Affine::IDENTITY, turns);
        let to = figure.mul(self.turned(i, taken));
        let was = self.drawn(self.by_then(other, when), when);
        let round = self.round(i, when);
        let was = round.map_or(was, |round| was.mul(round));
        let turn = turned_round(turns(was), to, u, || self.line(i, when));
        let back = Affine::translate(-q[0], -q[1]);
        let m = self.stood(i, when, Affine::translate(p[0], p[1]).mul(turn).mul(back));
        round.map_or(m, |round| m.mul(round))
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
            _ if now.from != now.to && now.u < 1.0 => None,
            Stand::On(i) if self.holds[i].slot => Some(i),
            to => self.closed_on(when, to),
        }
    }

    /// The hold whose hand is closed on what lies where it is by `to`: that has just
    /// let go of it there, or is about to take it.
    fn closed_on(&self, when: When, to: Stand) -> Option<usize> {
        let (spans, frame) = (&self.spans, local(&self.list, when.frame) + EARLY);
        let last = match to {
            Stand::Free => None,
            Stand::Left(i) => Some(i),
            // (Put there, not thrown.)
            Stand::On(k) => {
                let Span { from, before, .. } = spans[k];
                let gone = (0..spans.len()).filter(|i| spans[*i].until <= from + EARLY);
                let last = gone.max_by(|a, b| spans[*a].until.total_cmp(&spans[*b].until));
                last.filter(|i| from <= spans[*i].until + EARLY || before.unwrap_or(0.0) == 0.0)
            }
        };
        let closed = |i: &usize, side: usize| {
            let h = &self.holds[*i];
            h.nearby[side] && h.closes.as_ref().is_some_and(|c| c.at(when))
        };
        let next = spans.iter().position(|s| frame < s.from).filter(|i| closed(i, 0));
        match (last.filter(|i| closed(i, 1)), next) {
            (Some(l), Some(n)) if spans[n].from - frame < frame - spans[l].until => Some(n),
            (last, next) => last.or(next),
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
    pub kept: Known<f64>,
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
        vec![self.kept.or(near)]
    }
}

/// One of the places a thing that slots of figures show is drawn in.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Place {
    /// The slot that a hold has it in.
    Slot(usize),
    /// Its own; there while these holds have it in a slot, too.
    Own(Vec<usize>),
}

/// Where a thing is drawn in one of those: at no size while it is not there.
struct Shown {
    cell: Arc<Cell>,
    place: Place,
}

impl Motion for Shown {
    fn at(&self, t: f64) -> Vec<f64> {
        let Some(s) = self.cell.known() else {
            return self.cell.rest.clone();
        };
        let when = s.when(t);
        match (&self.place, s.in_slot(when)) {
            (Place::Own(_), None) => s.at(t),
            (Place::Own(too), Some(k)) if too.contains(&k) => s.at(t),
            (Place::Slot(i), Some(k)) if *i == k => numbers(s.within(k, when)),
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
/// is drawn before it is mirrored; 1 while it is; and its setting `side`.
pub(crate) struct Turned {
    pub cell: Arc<Cell>,
    /// The clock of who asks.
    pub chain: Vec<Timing>,
    /// It is drawn the other way round in itself (its setting `flip`): turned
    /// clockwise, it is so the other way there.
    pub flipped: bool,
}

impl Turned {
    fn of(m: Affine) -> [f64; 2] {
        // (Where the picture's down is in what it draws.)
        let Some(back) = turns(m).inverse() else {
            return [0.0; 2];
        };
        let (x, y) = back.apply(0.0, 1.0);
        [x.atan2(y).to_degrees(), f64::from(u8::from(m.det() < 0.0))]
    }
}

impl Motion for Turned {
    fn at(&self, t: f64) -> Vec<f64> {
        let Some(s) = self.cell.known() else {
            return vec![0.0; 3];
        };
        let t = film_time(&self.chain, t);
        let [turn, mirrored] = Turned::of(s.seen(t));
        vec![if self.flipped { -turn } else { turn }, mirrored, s.side(t)]
    }

    fn rest(&self, _: f64) -> Vec<f64> {
        vec![0.0; 4]
    }
}

/// How far below the hand of an arm what hangs from it ends ([`Solved::hangs`]):
/// the one it has, has next or had last.
pub(crate) struct Hangs {
    pub things: Vec<Arc<Cell>>,
    /// The arm: its figure's graph and node, and its top bone.
    pub arm: (usize, NodeId, usize),
    /// The figure's clock.
    pub chain: Vec<Timing>,
}

impl Motion for Hangs {
    fn at(&self, t: f64) -> Vec<f64> {
        let film = film_time(&self.chain, t);
        let all = self.things.iter().filter_map(|c| c.known()?.hangs(&self.arm, film));
        let near = all.min_by(|a, b| a.0.total_cmp(&b.0));
        near.map_or([0.0; 4], |n| n.1).to_vec()
    }

    fn rest(&self, _: f64) -> Vec<f64> {
        vec![0.0; 4]
    }
}

/// The params of a transform over a thing that slots show, for it in one of its
/// places.
pub(crate) fn shown(cell: &Arc<Cell>, place: Place) -> Vec<(String, Param)> {
    let motion = Shown {
        cell: cell.clone(),
        place,
    };
    let still = cell.solved.get().and_then(Weak::upgrade).is_some_and(|s| !s.changes());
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

/// From one turn (and stretch) to another. What is mirrored on the way turns
/// round, as a page does, not over its head.
fn turned_between(a: Affine, b: Affine, u: f64) -> Affine {
    let of = |m: Affine| match m.det() < 0.0 {
        true => {
            let mut v = numbers(m.mul(Affine::scale(-1.0, 1.0)));
            v[4] = -v[4];
            v
        }
        false => numbers(m),
    };
    let (a, b) = (of(a), of(b));
    let turn = (b[2] - a[2] + 180.0).rem_euclid(360.0) - 180.0;
    let size = |x: f64, y: f64| match x * y > 0.0 {
        true => x * (y / x).powf(u),
        false => x + (y - x) * u,
    };
    Affine::rotate((a[2] + turn * u).to_radians())
        .mul(Affine::skew_x((a[3] + (b[3] - a[3]) * u).to_radians()))
        .mul(Affine::scale(size(a[4], b[4]), size(a[5], b[5])))
}

/// [`turned_between`], where what is mirrored on the way turns round the line that
/// `line` says (radians, as it is drawn): a knife round its blade, which turns to
/// where it goes the short way.
fn turned_round(a: Affine, b: Affine, u: f64, line: impl FnOnce() -> Option<f64>) -> Affine {
    let turns_round = (a.det() < 0.0) != (b.det() < 0.0);
    let Some(line) = turns_round.then(line).flatten() else {
        return turned_between(a, b, u);
    };
    let up = line + std::f64::consts::FRAC_PI_2;
    let along = Affine::rotate(up);
    turned_between(a.mul(along), b.mul(along), u).mul(Affine::rotate(-up))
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

/// Where a point of a thing is for who has that the other way round
/// ([`Solved::round`]): a step in what the point is in.
pub(crate) struct Round {
    /// The thing.
    pub cell: Arc<Cell>,
    /// From the point to where that is stuck.
    pub own: Vec<Step>,
    pub whose: Whose,
}

/// Who has it.
pub(crate) enum Whose {
    /// Its hold of this number.
    Hold(usize),
    /// A hand of a figure (its graph and node), nearest to a moment of the film.
    Hand((usize, NodeId), f64),
}

impl Round {
    pub fn at(&self, fmt: &Format, when: When) -> Affine {
        let round = self.cell.known().and_then(|s| {
            let i = match &self.whose {
                Whose::Hold(i) => *i,
                Whose::Hand(figure, film) => s.had_by(figure, *film)?,
            };
            s.round(i, when)
        });
        let own = || product(&self.own, fmt, when);
        let there = round.and_then(|round| Some((own().inverse()?, round)));
        there.map_or(Affine::IDENTITY, |(back, round)| back.mul(round).mul(own()))
    }
}

/// How far off the place a thing is left on the hand is that leaves it there
/// ([`Solved::leaves`]).
pub(crate) struct Leaves {
    pub cell: Arc<Cell>,
    /// The figure (its graph and node), and the moment of the film.
    pub figure: (usize, NodeId),
    pub film: f64,
    /// The points of the thing it has it by, and leaves it by, as it is by itself.
    pub held: P,
    pub left: P,
    /// Px more, that the line says.
    pub more: P,
}

impl Motion for Leaves {
    fn at(&self, t: f64) -> Vec<f64> {
        let Some(s) = self.cell.known() else {
            return self.rest(t);
        };
        let by = s.leaves(&self.figure, self.film, self.held, self.left);
        vec![self.more[0] + by[0], self.more[1] + by[1]]
    }

    fn rest(&self, _: f64) -> Vec<f64> {
        (0..2).map(|k| self.more[k] + (self.held[k] - self.left[k])).collect()
    }
}

/// Numbers holds give, known once the film is laid out.
pub(crate) struct Cell {
    /// What messages call it.
    pub name: String,
    /// (The film has them, [`ultrafast_graph::Keeps`].)
    solved: OnceLock<Weak<Solved>>,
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
    fn known(&self) -> Option<Arc<Solved>> {
        let Some(solved) = self.solved.get() else {
            if self.laid.get().is_none() {
                guessed();
            }
            return None;
        };
        let solved = solved.upgrade();
        debug_assert!(solved.is_some(), "{}: its film is gone", self.name);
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
        let solved = self.0.solved.get().and_then(Weak::upgrade);
        solved.map_or_else(|| self.0.rest.clone(), |s| s.moves.rest())
    }

    fn alone(&self, k: usize, t: f64) -> Option<f64> {
        self.0.solved.get().filter(|_| k == REACHES)?.upgrade()?.reaches(t)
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
    solved: OnceLock<Arc<Solved>>,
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
            solved: OnceLock::new(),
        }
    }

    /// Now they are known, for as long as who gets this has it.
    pub fn set(&self, solved: Solved) -> Arc<Solved> {
        let solved = self.solved.get_or_init(|| Arc::new(solved));
        let _ = self.cell.solved.set(Arc::downgrade(solved));
        solved.clone()
    }

    /// What holds give, once that is worked out.
    pub fn solved(&self) -> Option<&Solved> {
        self.solved.get().map(|s| &**s)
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
