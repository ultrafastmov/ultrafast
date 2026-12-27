//! What should touch and doesn't: told from the film laid out, with no GPU and
//! no picture. Distances are what a viewer sees, px of the frame.

use super::places::{self, Beside, Laid, MOMENTS, P, Point, Shows, Spot, Step, When, apply, local, moments, product};
use super::solve::{self, Solved};
use super::{Holds, Kind, Line, Mover, Problem};
use crate::ops::Affine;
use std::collections::BTreeSet;
use std::sync::Arc;
use ultrafast_graph::rig::{GOES, goes};
use ultrafast_graph::snap::{Hold, Name, Part, Stand, To, unscoped};
use ultrafast_graph::used::{self, GRIP, part_of, sided};
use ultrafast_graph::{Flat, Format, Param, Timing};

/// Stretches a message lists one by one.
const LISTED: usize = 3;
/// Seconds a second hand may be beside a thing on its way to it, or from it.
const PASSING: f64 = 0.25;

/// A line's two points.
struct Pair<'a> {
    hold: &'a Hold,
    /// The clock of its list.
    list: Vec<Timing>,
    fmt: Format,
    /// The ways its thing is seen, with what it is stuck to beside it.
    ways: Vec<Way>,
    /// Other places that what it is stuck to is shown in, by the way each is
    /// beside.
    others: Vec<(usize, Way)>,
    by: Point,
    to: Point,
    /// Where the other hand has what a second one takes: it may have it
    /// anywhere between that and its own place.
    slides: Option<&'a Point>,
    /// That is the foot of a staff the other hand has.
    staff: bool,
    /// The foot of a staff: a hand may have that anywhere between its own
    /// place and there.
    foot: Option<Point>,
    /// A hand that brings what it has there by another point of that: it is
    /// where the solver puts it, not on the place itself.
    brings: Option<(&'a Solved, usize)>,
    /// The nodes that show the thing and what it is stuck to.
    me: String,
    other: Option<String>,
}

struct Way {
    /// Which of the thing's ways it is.
    mine: usize,
    beside: Beside,
    /// When both ends are on screen.
    shows: Shows,
    /// Those of the ways this is a shadow of, or an image in a mirror: while
    /// one of them is on screen this doesn't count.
    images: Vec<usize>,
}

/// How far up a staff with its foot at `foot` a hand may have it, that usually
/// does at `at`: the staff comes down to the ground through it.
fn above(foot: P, at: P) -> P {
    let up = |k: usize| at[k] + 0.35 * (at[k] - foot[k]);
    [up(0), up(1)]
}

impl Way {
    fn seen(&self, when: When) -> bool {
        self.shows.at(when)
    }
}

impl<'a> Pair<'a> {
    fn of(laid: &Laid, l: &'a Line) -> Result<Pair<'a>, String> {
        let scene = laid.scene;
        let clock = &scene.graphs[l.graph].chain;
        let spot = |p: &Option<Param>| p.as_ref().map(|p| Spot::new(p, clock));
        let point = |(g, n): (usize, Name), at: &Option<Param>| {
            let top = laid.top(g, &n.node);
            if laid.seen(&top) == 0 {
                return Err(format!("`{}` is not in the picture: nothing shows it", n.node));
            }
            Ok((laid.point(g, &n.node, &n.part, spot(at))?, top))
        };
        let what = scene.moved(l.graph, &l.hold.what);
        let grip = |n: &Name| matches!(&n.part, Part::Point(p) if sided(p).0 == GRIP);
        let staff = what.as_ref().ok().filter(|(_, n)| grip(n));
        let staff = staff.filter(|(g, n)| {
            let part = part_of(&scene.doc, scene.nodes(*g), &n.node);
            part.and_then(|c| c.held.as_deref()).is_some_and(used::stands)
        });
        let foot = staff.and_then(|(g, n)| {
            let part = Part::Point(used::FOOT.into());
            laid.point(*g, &n.node, &part, None).ok()
        });
        let (by, me) = what
            .and_then(|found| point(found, &l.hold.at))
            .map_err(|why| format!("`what`: {why}"))?;
        let (to, other) = match &l.hold.to {
            To::Place(p) => (solve::place(p, clock), None),
            To::Named(s) => {
                let (to, top) = scene
                    .find(l.graph, s)
                    .and_then(|found| point(found, &l.hold.to_at))
                    .map_err(|why| format!("`to`: {why}"))?;
                (to, Some(top))
            }
        };
        let mut ways: Vec<Way> = Vec::new();
        let mut others: Vec<(usize, Way)> = Vec::new();
        for k in laid.itself_first(&me) {
            let way = |beside: Beside| {
                let mut both = vec![(me.as_str(), k)];
                both.extend(other.as_ref().map(|o| (o.as_str(), beside.way)));
                Way {
                    mine: k,
                    beside,
                    shows: laid.shows(&both),
                    images: Vec::new(),
                }
            };
            let when = || moments(&l.hold, clock, &scene.doc.format);
            let all = match &other {
                Some(o) => laid.all_beside(&me, k, o, &when),
                None => vec![solve::here(laid.steps_over(&me, k, 0))],
            };
            let mut all = all.into_iter();
            let Some(first) = all.next() else { continue };
            let image = |b: &Beside| other.as_ref().is_some_and(|o| laid.images(o, first.way, b.way));
            let more = all.filter(|b| b.key() != first.key() && lost(&b.theirs).is_none() && !image(b));
            others.extend(more.map(|b| (ways.len(), way(b))));
            let mut first = way(first);
            first.images = (0..ways.len()).filter(|i| laid.images(&me, ways[*i].mine, k)).collect();
            ways.push(first);
        }
        let all = |w: &Way| [&w.beside.mine, &w.beside.theirs].into_iter().find_map(|s| lost(s));
        if let Some(why) = ways.iter().find_map(all).or(lost(&by.steps)).or(lost(&to.steps)) {
            return Err(why);
        }
        Ok(Pair {
            hold: &l.hold,
            list: clock.clone(),
            fmt: scene.doc.format,
            ways,
            others,
            by,
            to,
            slides: None,
            staff: false,
            foot,
            brings: None,
            me,
            other,
        })
    }

    /// Whether what it is stuck to is in another place too while it counts.
    fn also_elsewhere(&self) -> bool {
        if self.others.is_empty() {
            return false;
        }
        moments(self.hold, &self.list, &self.fmt).into_iter().any(|when| {
            self.others.iter().any(|(k, other)| {
                let (here, there) = (self.by_way(&self.ways[*k], when).1, self.by_way(other, when).1);
                other.seen(when) && (here[0] - there[0]).hypot(here[1] - there[1]) > near(&self.fmt)
            })
        })
    }

    /// The ways that show both at a moment, without shadows and images in
    /// mirrors of what is there itself.
    fn seen(&self, when: When) -> impl Iterator<Item = &Way> {
        let seen: Vec<bool> = self.ways.iter().map(|w| w.seen(when)).collect();
        let counts = move |(k, w): &(usize, &Way)| seen[*k] && !w.images.iter().any(|i| seen[*i]);
        self.ways.iter().enumerate().filter(counts).map(|(_, w)| w)
    }

    /// Where the two points are in the frame, by each of them.
    fn ends(&self, when: When) -> Vec<(P, P)> {
        self.seen(when).map(|w| self.by_way(w, when)).collect()
    }

    fn by_way(&self, w: &Way, when: When) -> (P, P) {
        let of = |steps: &[Step]| product(steps, &self.fmt, when);
        let shared = of(&w.beside.shared);
        let mine = shared.mul(of(&w.beside.mine)).mul(of(&self.by.steps));
        let theirs = shared.mul(of(&w.beside.theirs)).mul(of(&self.to.steps));
        let a = apply(mine, self.by.at.at(when));
        let foot = self.foot.as_ref().map(|foot| {
            let mine = shared.mul(of(&w.beside.mine)).mul(of(&foot.steps));
            apply(mine, foot.at.at(when))
        });
        if let Some((solved, i)) = self.brings {
            return (a, apply(shared.mul(of(&w.beside.mine)), solved.taken(i, when).0));
        }
        let t = local(&self.list, when.t);
        let eval = |p: &Option<Param>| p.as_ref().and_then(|p| p.eval(t));
        let at = match &self.to.line {
            None => self.to.at.at(when),
            Some(line) => match eval(&self.hold.along) {
                Some(f) => places::along(line, f[0]),
                None => {
                    let here = theirs.inverse().map(|back| apply(back, a));
                    here.map_or(line[0], |p| places::nearest(line, p))
                }
            },
        };
        let mut b = apply(theirs, at);
        if let Some(other) = self.slides {
            let theirs = shared.mul(of(&w.beside.theirs)).mul(of(&other.steps));
            let other = apply(theirs, other.at.at(when));
            b = places::nearest(&[other, if self.staff { above(other, b) } else { b }], a);
        }
        if let Some([x, y, ..]) = eval(&self.hold.offset).as_deref() {
            let m = places::turns(shared.mul(of(&w.beside.mine)));
            let d = apply(m, [*x, *y]);
            b = [b[0] + d[0], b[1] + d[1]];
        }
        // (A staff on the ground is had higher or lower.)
        (foot.map_or(a, |foot| places::nearest(&[above(foot, a), foot], b)), b)
    }

    /// How far apart they are, when either is on screen.
    fn apart(&self, when: When) -> Option<f64> {
        let inside =
            |p: P| (0.0..=self.fmt.width as f64).contains(&p[0]) && (0.0..=self.fmt.height as f64).contains(&p[1]);
        let ends = self.ends(when).into_iter().filter(|(a, b)| inside(*a) || inside(*b));
        ends.map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1])).reduce(f64::max)
    }

    /// What its thing is at, when it is seen.
    fn here(&self, when: When) -> Option<P> {
        self.ends(when).first().map(|e| e.0)
    }

    /// The frames its window is open in.
    fn frames(&self) -> Vec<u64> {
        let of = |f: &u64| {
            let t = self.fmt.time_of(*f);
            self.hold.when.holds(local(&self.list, t))
        };
        let all: Vec<u64> = (0..self.fmt.frame_count()).filter(of).collect();
        // (Only those it is seen in count against how many are looked at.)
        let shown: Vec<u64> = all
            .into_iter()
            .filter(|f| {
                let when = When::at(self.fmt.time_of(*f));
                self.ways.iter().any(|w| w.seen(when))
            })
            .collect();
        let every = shown.len().div_ceil(MOMENTS).max(1);
        shown.into_iter().step_by(every).collect()
    }

    fn to_name(&self) -> String {
        match &self.hold.to {
            To::Named(s) => format!("`{s}`"),
            To::Place(p) => match p.eval(0.0).as_deref() {
                Some([x, y, ..]) => format!("[{x:.0}, {y:.0}]"),
                _ => "its place".into(),
            },
        }
    }
}

fn lost(steps: &[Step]) -> Option<String> {
    let (id, op) = places::lost(steps)?;
    Some(format!(
        "seen through `{id}` (a `{op}`): where that puts a point isn't known"
    ))
}

/// Frames in a row, with the most px apart in them.
struct Stretch {
    from: u64,
    to: u64,
    px: f64,
}

/// Frames in which things are further apart than `limit`, as stretches: those
/// next to each other together.
fn stretches(apart: &[(u64, f64)], limit: f64, gap: u64) -> Vec<Stretch> {
    let mut out: Vec<Stretch> = Vec::new();
    for (f, px) in apart.iter().filter(|(_, px)| *px > limit) {
        match out.last_mut() {
            Some(s) if f - s.to <= gap => {
                s.to = *f;
                s.px = s.px.max(*px);
            }
            _ => out.push(Stretch {
                from: *f,
                to: *f,
                px: *px,
            }),
        }
    }
    out
}

/// `from 2.1 to 2.6 s`, the worst first few of them.
fn times(list: &[Stretch], fps: f64) -> String {
    let one = |s: &Stretch| {
        let (a, b) = (s.from as f64 / fps, (s.to + 1) as f64 / fps);
        format!("from {a:.1} to {b:.1} s")
    };
    let said: Vec<String> = list.iter().take(LISTED).map(one).collect();
    let more = match list.len().saturating_sub(LISTED) {
        0 => String::new(),
        n => format!(" (and {n} more times)"),
    };
    said.join(", ") + &more
}

/// Everything in `holds` that should touch and doesn't, and what is wrong
/// with how things are taken and let go.
pub(super) fn all(flat: &Flat, holds: &Holds) -> Vec<Problem> {
    let mut out = holds.problems.clone();
    let laid = Laid::of(&holds.scene, flat, super::held_things(holds));
    // What each line says of itself is worked out side by side.
    let mut jobs: Vec<Job> = holds.touches.iter().map(Job::Touch).collect();
    for m in &holds.movers {
        if m.numbers.cell.solved.get().is_some() {
            jobs.extend((0..m.lines.len()).map(|k| Job::Line(&holds.movers, m, k)));
        }
    }
    for g in 0..holds.scene.graphs.len() {
        for (id, n) in holds.scene.nodes(g).iter().filter(|(_, n)| n.op == "rig") {
            // (What a line moves is looked at with the line.)
            let lines: Vec<usize> = holds
                .movers
                .iter()
                .filter(|m| (m.graph, &m.id) == (g, id))
                .filter_map(|m| match m.kind {
                    Kind::Limb(top) => Some(top),
                    _ => None,
                })
                .collect();
            if n.params.keys().any(|k| k.starts_with("reach_")) {
                jobs.push(Job::Figure(g, id, lines));
            }
            if steps(n) {
                // (The lines that move all of it.)
                let whole = holds.movers.iter().filter(|m| m.kind == Kind::Drawing);
                let mine = whole.filter(|m| super::figure_of(&holds.scene, m.graph, &m.id, 0) == Some((g, id.clone())));
                jobs.push(Job::Walk(g, id, mine.flat_map(|m| &m.lines).collect()));
            }
        }
    }
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 6);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let found = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..workers.min(jobs.len()) {
            s.spawn(|| {
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(job) = jobs.get(k) else { break };
                    let said = job.look(&laid);
                    found.lock().unwrap_or_else(|e| e.into_inner()).push((k, said));
                }
            });
        }
    });
    let mut found = found.into_inner().unwrap_or_else(|e| e.into_inner());
    found.sort_by_key(|(k, _)| *k);
    // (A figure or a line a shot shows through two cameras is said of once.)
    let mut said: BTreeSet<(String, String)> = BTreeSet::new();
    for p in found.into_iter().flat_map(|(_, said)| said) {
        let own = p.node.rsplit('/').next().unwrap_or(&p.node).to_string();
        let once = p.message.starts_with(ONCE);
        if !out.contains(&p) && (!once || said.insert((own, p.message.clone()))) {
            out.push(p);
        }
    }
    for p in &mut out {
        if let Some(m) = p.message.strip_prefix(ONCE) {
            p.message = m.to_string();
        }
    }
    let mut rings: BTreeSet<Vec<String>> = BTreeSet::new();
    for m in &holds.movers {
        let Some(mut names) = m.numbers.shared.ring() else {
            continue;
        };
        names.sort();
        names.dedup();
        if rings.insert(names.clone()) {
            let names: Vec<String> = names.iter().map(|n| format!("`{n}`")).collect();
            out.push(Problem {
                node: m.lines.first().map_or(String::new(), |l| l.hold.id.clone()),
                message: match names.as_slice() {
                    [one] => format!("{one} waits for itself: it is stuck to something that moves with it"),
                    _ => format!(
                        "{} wait for each other: leave one of their lines out, or put more time between them (each sets \
                         off before it gets there)",
                        names.join(" and ")
                    ),
                },
                error: true,
            });
        }
    }
    out
}

/// Something to look at.
enum Job<'a> {
    Touch(&'a Line),
    /// A line of something that is moved, one of all these.
    Line(&'a [Mover], &'a Mover, usize),
    /// A figure whose limbs were told where to reach, but for these.
    Figure(usize, &'a String, Vec<usize>),
    /// A figure that steps as it travels, and the lines that move all of it.
    Walk(usize, &'a String, Vec<&'a Line>),
}

impl Job<'_> {
    fn look(&self, laid: &Laid) -> Vec<Problem> {
        match self {
            Job::Touch(l) => touch(laid, l),
            Job::Line(all, m, k) => line(laid, all, m, *k),
            Job::Figure(g, id, lines) => figure(laid, *g, id, lines),
            Job::Walk(g, id, lines) => walks(laid, *g, id, lines),
        }
    }
}

/// Marks what is said only once of a figure, or of a line, however many
/// cameras show its shot (how it walks, what it holds behind its body).
const ONCE: &str = "\u{3}";

/// Whether a node is a figure, or a part that is one, that steps as it
/// travels or goes somewhere by itself.
fn steps(n: &ultrafast_graph::Node) -> bool {
    if goes(n) {
        return true;
    }
    let gait =
        matches!(n.params.get("gait"), Some(Param::Text(g)) if ["walk", "run", "trot", "gallop"].contains(&g.as_str()));
    gait && n.params.get("travel").is_some_and(Param::is_animated)
}

/// What looks wrong with how a figure walks, where it is seen.
fn walks(laid: &Laid, g: usize, id: &str, held: &[&Line]) -> Vec<Problem> {
    let scene = laid.scene;
    let top = laid.top(g, id);
    let Some(rig) = scene.rig(g, id).filter(|_| laid.seen(&top) > 0) else {
        return Vec::new();
    };
    let chain = scene.clock(g, id);
    let fmt = scene.doc.format;
    let ways: Vec<Shows> = (0..laid.seen(&top)).map(|k| laid.shows(&[(&top, k)])).collect();
    let seen: Vec<f64> = (0..fmt.frame_count())
        .map(|f| When::at(fmt.time_of(f)))
        .filter(|when| ways.iter().any(|w| w.at(*when)))
        .map(|when| local(&chain, when.t))
        .collect();
    let called = called(laid, g, id);
    let mut out: Vec<Problem> = (rig.walk_notes(&seen).into_iter())
        .map(|m| warning(&called, format!("{ONCE}{m}")))
        .collect();
    // (Stuck by a point of it, it goes nowhere.)
    let ways = rig.under_way();
    for l in held {
        let list = &scene.graphs[l.graph].chain;
        let stuck = |t: f64| {
            let own = local(&chain, t);
            ways.iter().any(|w| own > w.0 && own < w.1) && l.hold.when.holds(local(list, t))
        };
        let times: Vec<f64> = (0..fmt.frame_count())
            .map(|f| fmt.time_of(f))
            .filter(|t| stuck(*t))
            .collect();
        if let (Some(a), Some(b), true) = (times.first(), times.last(), times.len() > 3) {
            let to = match &l.hold.to {
                To::Named(s) => format!("`{s}`"),
                To::Place(_) => "a place".into(),
            };
            out.push(warning(
                &l.hold.id,
                format!(
                    "`{}` is stuck to {to} from {a:.1} to {b:.1} s while its figure walks somewhere, so it doesn't get there: end this line (`until`) before it sets off, or say where it starts by the figure's `position` instead",
                    l.hold.what
                ),
            ));
        }
    }
    out
}

/// A figure named as the film names it: a part that is a figure, by the part.
fn called(laid: &Laid, g: usize, id: &str) -> String {
    let scene = laid.scene;
    let part = scene.graphs[g]
        .component
        .as_ref()
        .and_then(|c| scene.doc.components.get(c));
    let whole = part.is_some_and(|c| c.rest.as_deref() == Some(id) || c.output == id);
    let shot = scene.graphs[g]
        .component
        .as_ref()
        .is_none_or(|c| c.starts_with("sequence:"));
    let called = match &scene.graphs[g].of {
        Some((up, at)) if whole && !shot => format!("{}{at}", scene.graphs[*up].prefix),
        _ => format!("{}{id}", scene.graphs[g].prefix),
    };
    called.strip_suffix('/').unwrap_or(&called).to_string()
}

/// Px of the frame that are seen as touching.
fn near(fmt: &Format) -> f64 {
    fmt.height as f64 / 100.0
}

fn warning(node: &str, message: String) -> Problem {
    Problem {
        node: node.to_string(),
        message,
        error: false,
    }
}

fn touch(laid: &Laid, l: &Line) -> Vec<Problem> {
    // (It is looked at where its things are shown.)
    let (scene, what) = (laid.scene, &l.hold.what);
    let found = scene.moved(l.graph, what);
    let hidden = found.is_ok_and(|(g, n)| laid.seen(&laid.top(g, &n.node)) == 0);
    let left_out = |to: &To| matches!(to, To::Named(s) if scene.counts_elsewhere(l.graph, what, s));
    if hidden && scene.is_spare(l.graph, what) || left_out(&l.hold.to) {
        return Vec::new();
    }
    let pair = match Pair::of(laid, l) {
        Ok(p) => p,
        Err(why) => {
            return vec![Problem {
                node: l.hold.id.clone(),
                message: why,
                error: true,
            }];
        }
    };
    let fps = pair.fmt.fps;
    let frames = pair.frames();
    let mut out: Vec<Problem> = twice(&pair).into_iter().collect();
    let apart: Vec<(u64, f64)> = frames
        .iter()
        .filter_map(|f| Some((*f, pair.apart(When::at(pair.fmt.time_of(*f)))?)))
        .collect();
    if apart.is_empty() {
        out.push(warning(
            &l.hold.id,
            format!("`{}` and {} are never seen at once then", l.hold.what, pair.to_name()),
        ));
        return out;
    }
    let off = stretches(&apart, l.hold.within.unwrap_or(near(&pair.fmt)), gap(&frames, fps));
    if let Some(px) = off.iter().map(|s| s.px).reduce(f64::max) {
        out.push(warning(
            &l.hold.id,
            format!(
                "`{}` misses {} by up to {px:.0} px {}",
                l.hold.what,
                pair.to_name(),
                times(&off, fps)
            ),
        ));
    }
    out
}

/// Whether a line tells a figure where to go, by a name of the engine's: its
/// hand goes to where it has a thing as that stands there, not to the place.
fn told(what: &str) -> bool {
    what.rsplit_once('.').is_some_and(|(_, p)| p.starts_with(GOES))
}

/// That what a line goes to is in more than one place.
fn twice(pair: &Pair) -> Option<Problem> {
    let said = || {
        let what = match told(&pair.hold.what) {
            true => "it".to_string(),
            false => format!("`{}`", pair.hold.what),
        };
        format!(
            "{} is shown in more than one place: {what} goes by the one on top. To choose, give each time a line (`from`, `until`), or make it a part, use it twice and name one",
            pair.to_name(),
        )
    };
    pair.also_elsewhere().then(|| warning(&pair.hold.id, said()))
}

/// Misses this many frames apart are one miss.
fn gap(frames: &[u64], fps: f64) -> u64 {
    let step = frames.windows(2).map(|w| w[1] - w[0]).min().unwrap_or(1);
    step.max((fps * 0.1).round() as u64)
}

fn line(laid: &Laid, all: &[Mover], m: &Mover, k: usize) -> Vec<Problem> {
    let l = &m.lines[k];
    let Some(solved) = m.numbers.cell.solved.get() else {
        return Vec::new();
    };
    // (What is looked at isn't touched.)
    if matches!(m.kind, Kind::Look | Kind::Gaze) {
        return Vec::new();
    }
    let Ok(mut pair) = Pair::of(laid, l) else {
        return Vec::new();
    };
    let Some(i) = solved.holds.iter().position(|h| h.hold.id == l.hold.id) else {
        return Vec::new();
    };
    // (On a staff that is anywhere down to its foot.)
    let h = &solved.holds[i];
    match m.kind {
        // (Who has it the other way round has it by its other side.)
        Kind::Drawing => pair.by.steps.push(Step::Round(Arc::new(solve::Round {
            cell: m.numbers.cell.clone(),
            own: h.by.steps.clone(),
            whose: solve::Whose::Hold(i),
        }))),
        Kind::Limb(_) => pair.to.steps = h.to.steps.clone(),
        _ => {}
    }
    pair.slides = h.first.and(h.foot.as_ref()).or(h.slides.as_ref());
    pair.staff = h.first.is_some();
    pair.brings = (l.brings.is_some() || h.palm.is_some()).then_some((solved, i));
    let mut out: Vec<Problem> = twice(&pair).into_iter().collect();
    let (fmt, fps) = (pair.fmt, pair.fmt.fps);
    let frames = pair.frames();
    let counts = |f: &u64| solved.holding(When::at(fmt.time_of(*f))) == Stand::On(i);
    let told = told(&l.hold.what);
    // (A hand has to be where it brings something for as long as it has that.)
    let brought = l.brings.as_ref().and_then(|b| {
        let at = (b.at).unwrap_or_else(|| places::film_time(&pair.list, l.hold.when.from));
        let (g, thing) = laid.scene.moved(l.graph, &b.held.0).ok()?;
        let mut things = all.iter().filter(|m| m.kind == Kind::Drawing);
        let thing = things.find(|m| (m.graph, &m.id) == (g, &thing.node))?;
        let solved = thing.numbers.cell.solved.get()?;
        Some((solved, solved.holding(When::at(at))))
    });
    let has = |f: &u64| {
        let same = |(thing, by): &(&Solved, Stand)| thing.holding(When::at(fmt.time_of(*f))) == *by;
        brought.as_ref().is_none_or(same)
    };
    // (A second hand is there only when it gets near.)
    let there = |f: u64| match pair.slides {
        Some(_) => solved.taken(i, When::at(fmt.time_of(f))).1,
        None => 1.0,
    };
    let apart: Vec<(u64, f64)> = frames
        .iter()
        .filter(|f| !told && counts(f) && has(f) && there(**f) > 0.5)
        .filter_map(|f| Some((*f, pair.apart(When::at(fmt.time_of(*f)))?)))
        .collect();
    let mut off = stretches(&apart, near(&fmt), gap(&frames, fps));
    // (And it isn't short of it as it lets go, or comes to it, nor for a moment
    // on the way by so little that nobody sees it.)
    off.retain(|s| {
        let has = |(f, px): &(u64, f64)| (s.from..=s.to).contains(f) && *px > 2.0 * near(&fmt) && there(*f) > 0.98;
        (s.to - s.from) as f64 > PASSING * fps || pair.slides.is_none() || apart.iter().any(has)
    });
    if let Some(px) = off.iter().map(|s| s.px).reduce(f64::max) {
        let (what, to, when) = (&l.hold.what, pair.to_name(), times(&off, fps));
        out.push(warning(
            &l.hold.id,
            match m.kind {
                Kind::Limb(_) if let Some(b) = &l.brings => {
                    let by = unscoped(&b.left.0).map_or(b.left.0.as_str(), |(_, name)| name);
                    format!("`{what}` can't bring `{by}` to {to}: {px:.0} px short {when}")
                }
                Kind::Limb(_) => format!("`{what}` can't reach {to}: {px:.0} px short {when}"),
                _ => format!("`{what}` is up to {px:.0} px off {to} {when}"),
            },
        ));
    }
    if solved.ways.len() > 1 {
        let both = |f: &&u64| {
            let keys: BTreeSet<_> = pair.seen(When::at(fmt.time_of(**f))).map(|w| w.beside.key()).collect();
            keys.len() > 1
        };
        if let Some(f) = frames.iter().filter(|f| counts(f)).find(both) {
            out.push(warning(
                &l.hold.id,
                format!(
                    "two cameras show `{}` at once, at {:.1} s, and it stands at another depth than {}: it is right for one of them",
                    l.hold.what,
                    *f as f64 / fps,
                    pair.to_name()
                ),
            ));
        }
    }
    if matches!(m.kind, Kind::Drawing | Kind::Limb(_)) {
        out.extend(jumps(&pair, l, solved));
    }
    if m.kind == Kind::Drawing {
        out.extend(left(&pair, l, solved));
        let held: Vec<When> = frames
            .iter()
            .filter(|f| counts(f))
            .map(|f| When::at(fmt.time_of(*f)))
            .collect();
        // (In a slot of its figure it is behind the body too.)
        if !solved.holds.iter().any(|h| h.slot && h.hold.id == l.hold.id) {
            out.extend(in_front(laid, &pair, l, &held));
        }
    }
    out
}

/// Whether a thing hangs from a hand its holder's own body hides, and is
/// drawn over the holder all the same: there it floats in front of the body
/// with no hand on it. (`held`: moments the line holds it.)
fn in_front(laid: &Laid, pair: &Pair, l: &Line, held: &[When]) -> Option<Problem> {
    let (To::Named(to), Some(bone), Some(other)) = (&l.hold.to, &pair.to.bone, &pair.other) else {
        return None;
    };
    let scene = laid.scene;
    let rig = scene.rig(bone.graph, &bone.rig_id)?;
    if !rig.behind_body(bone.bone) {
        return None;
    }
    let over = |w: &Way| laid.drawn_over(&pair.me, w.mine, other, w.beside.way);
    pair.ways
        .iter()
        .find(|w| held.iter().any(|when| w.seen(*when)) && over(w))?;
    let (_, holder) = scene.find(l.graph, to).ok()?;
    let holder = holder.node;
    // (The same point of the hand drawn in front, when it has one.)
    let near = to.rfind(['.', '#']).and_then(|i| {
        let other = format!("{}{}", &to[..i], to[i..].replace("far", "near"));
        let (g, n) = scene.find(l.graph, &other).ok().filter(|_| other != *to)?;
        let b = laid.point(g, &n.node, &n.part, None).ok()?.bone?;
        let r = scene.rig(b.graph, &b.rig_id)?;
        (!r.behind_body(b.bone)).then_some(other)
    });
    let instead = match near {
        Some(n) => format!("hold it in the hand drawn in front (`{n}`)"),
        None => "hold it in a hand drawn in front of the body".to_string(),
    };
    Some(warning(
        &l.hold.id,
        format!(
            "{ONCE}`{}` hangs from `{to}`, which `{holder}` draws behind its body, but it is drawn over `{holder}`: \
             it floats in front of the body with no hand on it. Draw it under `{holder}` (before it in their `over`), or {instead}",
            l.hold.what
        ),
    ))
}

/// Where it jumps as it is taken or let go.
fn jumps(pair: &Pair, l: &Line, solved: &Solved) -> Vec<Problem> {
    let (fmt, fps) = (pair.fmt, pair.fmt.fps);
    let mut out = Vec::new();
    let span = l.hold.when;
    for (t, how) in [(span.from, "is taken to"), (span.until, "is let go by")] {
        if !t.is_finite() {
            continue;
        }
        let film = places::film_time(&pair.list, t);
        // The first frame after.
        let f = (film * fps - 1e-3).ceil();
        if f < 2.0 || f + 1.0 >= fmt.frame_count() as f64 {
            continue;
        }
        let at = |d: f64| {
            let when = When::at((f + d) / fps);
            pair.here(when).map(|p| (p, local(&pair.list, when.t)))
        };
        let (Some(a), Some(b), Some(c), Some(d)) = (at(-2.0), at(-1.0), at(0.0), at(1.0)) else {
            continue;
        };
        // (A clock that cuts or starts over makes its own jump.)
        let step = (b.1 - a.1, c.1 - b.1);
        if (step.0 - step.1).abs() > 1e-6 {
            continue;
        }
        let far = |a: P, b: P| (a[0] - b[0]).hypot(a[1] - b[1]);
        let usual = far(a.0, b.0).max(far(c.0, d.0));
        let jump = far(b.0, c.0);
        // (Something else may hold it by then.) A few px are seen.
        let here = solved.holding(When::at((f + 0.0) / fps));
        let seen = 0.4 * near(&fmt);
        if jump > 2.0 * usual + seen && here != Stand::Free || jump > 4.0 * usual + 2.0 * near(&fmt) {
            let hint = match how {
                "is taken to" => "bring them nearer, so that the hand gets to it (`before` floats it there)",
                _ => {
                    "bring them nearer, so that the hand gets it there (`after` or the next line's `before` floats it)"
                }
            };
            out.push(warning(
                &l.hold.id,
                format!(
                    "`{}` jumps {jump:.0} px as it {how} {} at {film:.1} s: {hint}",
                    l.hold.what,
                    pair.to_name()
                ),
            ));
        }
    }
    out
}

/// Whether it is let go in mid-air: what held it goes on without it.
fn left(pair: &Pair, l: &Line, solved: &Solved) -> Vec<Problem> {
    let (fmt, fps) = (pair.fmt, pair.fmt.fps);
    let t = l.hold.when.until;
    if !t.is_finite() || l.hold.lands || matches!(l.hold.to, To::Place(_)) {
        return Vec::new();
    }
    let film = places::film_time(&pair.list, t);
    let first = (film * fps - 1e-3).ceil().max(1.0) as u64;
    let mut last = None;
    let mut away = 0.0f64;
    let mut begins = None;
    for f in first..fmt.frame_count() {
        let when = When::at(fmt.time_of(f));
        if solved.holding(when) != solved.holding(When::at(fmt.time_of(first))) || !is_left(solved, when) {
            break;
        }
        let Some((a, b)) = pair.ends(when).first().copied() else {
            break;
        };
        away = away.max((a[0] - b[0]).hypot(a[1] - b[1]));
        begins.get_or_insert(f);
        last = Some(f);
        if f - first > (fps * 3.0) as u64 {
            break;
        }
    }
    let (Some(a), Some(b)) = (begins, last) else {
        return Vec::new();
    };
    if away < 4.0 * near(&fmt) || ((b - a) as f64) < fps * 0.2 {
        return Vec::new();
    }
    vec![warning(
        &l.hold.id,
        format!(
            "`{}` is held by nothing after {film:.1} s and stays in the air as {} goes on: say where it lands with a line `to` there (or `then` \"stay\")",
            l.hold.what,
            pair.to_name()
        ),
    )]
}

fn is_left(solved: &Solved, when: When) -> bool {
    matches!(solved.holding(when), Stand::Left(_))
}

/// The limbs of a figure that are told to reach what they can't (`lines`:
/// those lines move).
fn figure(laid: &Laid, g: usize, id: &str, lines: &[usize]) -> Vec<Problem> {
    let scene = laid.scene;
    let top = laid.top(g, id);
    let (Some(rig), true) = (scene.rig(g, id), laid.seen(&top) > 0) else {
        return Vec::new();
    };
    let chain = scene.clock(g, id);
    let fmt = scene.doc.format;
    let ways: Vec<(Vec<Step>, Shows)> = (laid.itself_first(&top).into_iter())
        .map(|k| (laid.steps_over(&top, k, 0), laid.shows(&[(&top, k)])))
        .collect();
    let shown: Vec<u64> = (0..fmt.frame_count())
        .filter(|f| {
            let when = When::at(fmt.time_of(*f));
            ways.iter().any(|w| w.1.at(when))
        })
        .collect();
    let every = shown.len().div_ceil(MOMENTS / 2).max(1);
    let frames: Vec<u64> = shown.into_iter().step_by(every).collect();
    let mut by_limb: std::collections::BTreeMap<usize, Vec<(u64, f64)>> = Default::default();
    for f in &frames {
        let when = When::at(fmt.time_of(*f));
        let Some(w) = ways.iter().find(|w| w.1.at(when)) else {
            continue;
        };
        let over: Affine = product(&w.0, &fmt, when);
        for r in rig.reaching(local(&chain, when.t)) {
            if lines.contains(&r.limb) || r.much < 0.95 {
                continue;
            }
            let (a, b) = (apply(over, r.is), apply(over, r.to));
            let inside = |p: P| (0.0..=fmt.width as f64).contains(&p[0]) && (0.0..=fmt.height as f64).contains(&p[1]);
            if inside(a) || inside(b) {
                let px = (a[0] - b[0]).hypot(a[1] - b[1]);
                by_limb.entry(r.limb).or_default().push((*f, px));
            }
        }
    }
    let called = called(laid, g, id);
    let mut out = Vec::new();
    for (limb, apart) in by_limb {
        let off = stretches(&apart, near(&fmt), gap(&frames, fmt.fps));
        if let Some(px) = off.iter().map(|s| s.px).reduce(f64::max) {
            out.push(warning(
                &called,
                format!(
                    "`{}` can't reach as far as it is told: {px:.0} px short {}",
                    rig.name(limb),
                    times(&off, fmt.fps)
                ),
            ));
        }
    }
    out
}

/// Whether anything in a document can be looked at here.
pub(crate) fn wanted(doc: &ultrafast_graph::Document) -> bool {
    // (Any node: a part, a pack's person among them, hands what it doesn't
    // take itself on to its figure.)
    let reaches = |n: &ultrafast_graph::Node| n.params.keys().any(|k| k.starts_with("reach_"));
    // (What figures do asks for holds.)
    let does = |n: &ultrafast_graph::Node| ultrafast_graph::rig::names_things(&n.items);
    let any = |nodes: &std::collections::BTreeMap<String, ultrafast_graph::Node>| {
        nodes
            .values()
            .any(|n| super::used_by_node(n) || reaches(n) || does(n) || steps(n) || super::held::gives(doc, n))
    };
    any(&doc.nodes) || doc.components.values().any(|c| any(&c.nodes))
}
