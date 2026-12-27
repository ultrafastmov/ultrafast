//! Where a figure goes by itself that is seen from the front, or from behind:
//! it comes toward us along the ground, bigger and bigger, or goes away. All of
//! that is in where it stands and how big it is, at each moment; the figure
//! from the side that it is seen by steps as fast as that goes.

use super::acts::{Act, Does};
use super::trip::{self, Stands, Went};
use super::view::Begins;
use super::*;
use crate::computed::{Computed, Shared};

/// When what has it low ends because it sets off: a param of the rig for each
/// of those, by its name.
const ENDS: &str = "comes_ends_";
/// Its gait from each moment on: when, and which.
pub(super) const GAITS: &str = "comes_gaits";

/// Of how high its hips are: how far from somebody it goes to it stops, and
/// from a thing; and how much higher than the ground a step may be.
const WITH: f64 = 0.7;
const BESIDE: f64 = 0.35;
const STEP: f64 = 0.5;

/// How high our eyes are who see it: metres. What is as high as that stays
/// there in the picture as it comes nearer.
const EYES: f64 = 1.6;
/// Of its height, how high its neck is; and the least it gets as it goes away,
/// of how big it was.
const NECK: f64 = 0.785;
const SMALLEST: f64 = 0.12;

/// What it does that counts for that, one after another.
enum Turn {
    /// It sits, or kneels: from when, until when, and how long it takes to get
    /// up from there.
    Low { at: f64, until: f64, after: f64 },
    Goes {
        /// Its place among what it does.
        act: usize,
        gait: Gait,
        /// Own px a second it usually goes so.
        pace: f64,
        does: Box<Act>,
    },
}

/// The place it is at (on the ground), and its size there.
type Spot = (P, f64);

/// One way it goes.
#[derive(Debug, Clone, Copy)]
struct Along {
    act: usize,
    gait: Gait,
    from: f64,
    at: f64,
    /// Seconds it takes to get going, and to stop.
    eases: [f64; 2],
    a: Spot,
    b: Spot,
}

/// How many numbers of [`Paths`] say one.
const PER_WAY: usize = 12;

/// Own px it goes between two places, for feet that keep their places in the
/// picture as it gets bigger. `slope`: how much lower what is ahead of it is.
fn long((p, s): Spot, (q, r): Spot, slope: f64) -> f64 {
    // (Along a line on the ground x and y change as the size of what is there
    // does: evenly over how far away that is, 1 / size.)
    let d = sub(q, p);
    let far = d[0].hypot(d[1] / slope) / s;
    let x = s / r;
    match (x - 1.0).abs() < 1e-6 {
        true => far,
        false => far * x * x.ln() / (x - 1.0),
    }
}

impl Along {
    /// Where it is at `t`: as far along as its pace has it.
    fn spot(&self, t: f64) -> Spot {
        let ((p, s), (q, r)) = (self.a, self.b);
        let e = trip::part([self.from, self.at], self.eases, t);
        if e <= 0.0 || e >= 1.0 {
            return if e <= 0.0 { self.a } else { self.b };
        }
        let (z, y) = (1.0 / s, 1.0 / r);
        // (Its own px are the same each second.)
        let far = z * (y / z).powf(e);
        let u = if (y / z - 1.0).abs() < 1e-6 {
            e
        } else {
            (far - z) / (y - z)
        };
        let at = |k: usize| (p[k] * z * (1.0 - u) + q[k] * y * u) / far;
        ([at(0), at(1)], 1.0 / far)
    }

    fn write(&self, out: &mut Vec<f64>) {
        let gait = Gait::NAMES.iter().position(|g| g.1 == self.gait).unwrap_or(0);
        out.extend([self.act as f64, gait as f64, self.from, self.at]);
        out.extend(self.eases);
        for ([x, y], size) in [self.a, self.b] {
            out.extend([x, y, size]);
        }
    }

    fn read(v: &[f64]) -> Along {
        let spot = |k: usize| ([v[k], v[k + 1]], v[k + 2]);
        Along {
            act: v[0] as usize,
            gait: Gait::NAMES[v[1] as usize].1,
            from: v[2],
            at: v[3],
            eases: [v[4], v[5]],
            a: spot(6),
            b: spot(9),
        }
    }
}

/// Where it stands before it goes anywhere.
#[derive(Clone)]
struct Starts {
    position: Option<Param>,
    begins: Option<Begins>,
    scale: Option<Param>,
}

impl Starts {
    fn at(&self, t: f64) -> Spot {
        let t = t.max(0.0);
        let size = gait::number(self.scale.as_ref(), t, 1.0);
        let on = self.begins.as_ref().and_then(|b| b.at(t, size));
        let at = place(self.position.as_ref(), t).or(on).unwrap_or([0.0; 2]);
        (at, size)
    }
}

/// All the ways it goes, worked out once.
struct Paths {
    turns: Vec<Turn>,
    starts: Starts,
    slope: f64,
    /// How high its hips are, how far before it a hand easily gets, and how
    /// high our eyes are: own px.
    tall: f64,
    near: f64,
    eyes: f64,
}

/// `v` as a place.
fn place(p: Option<&Param>, t: f64) -> Option<P> {
    let v = p?.eval(t)?;
    Some([*v.first()?, *v.get(1)?])
}

/// The node `n` of `rig`, seen from the front or from behind, with where it goes
/// worked into its place, its size and how it steps; and those ways.
pub(super) fn told(rig: &Rig, n: &Node) -> (Node, Arc<Shared>) {
    let mut n = n.clone();
    let (tall, metres) = (rig.tall(), rig.metres());
    let turns = rig.acts.iter().enumerate().filter_map(|(k, a)| match a.does {
        Does::Go(g) => Some(Turn::Goes {
            act: k,
            gait: g,
            pace: g.usual(rig.legs <= 2) * tall / (metres.1 / gait::G).sqrt(),
            does: Box::new(a.clone()),
        }),
        _ if a.way.is_some() => Some(Turn::Low {
            at: a.at,
            until: a.until,
            after: a.after,
        }),
        _ => None,
    });
    let turns: Vec<Turn> = turns.collect();
    let goes: Vec<Gait> = turns
        .iter()
        .filter_map(|t| {
            if let Turn::Goes { gait, .. } = t {
                Some(*gait)
            } else {
                None
            }
        })
        .collect();
    let lows: Vec<String> = (rig.acts.iter().filter(|a| a.way.is_some()))
        .map(|a| a.name.clone())
        .collect();
    let param = |k: &str| rig.params.get(k).cloned();
    let starts = Starts {
        begins: rig.begins(),
        position: param("position"),
        scale: param("scale"),
    };
    let own = rig.parts.head.map_or(tall * metres.0 / metres.1, |h| {
        (rig.parts.hip[1] + tall - rig.bones[h].pivot[1]) / NECK
    });
    let paths = Shared::new(Paths {
        turns,
        starts: starts.clone(),
        slope: rig.slope,
        tall,
        near: super::view::BEFORE * rig.parts.arm,
        eyes: (EYES / metres.0 * own).max(1.0),
    });
    let of = Shared::new(Nears {
        paths: paths.clone(),
        starts,
        lows: lows.len(),
        goes: goes.len(),
    });
    let mut told = |name: String, from: usize, len: usize| {
        let of = of.clone();
        n.params.insert(name, Param::Computed(Computed { of, from, len }));
    };
    told("position".into(), 0, 2);
    told("scale".into(), 2, 1);
    told(GAITS.into(), 3, 2 * goes.len());
    for (k, name) in lows.iter().enumerate() {
        told(format!("{ENDS}{name}"), 3 + 2 * goes.len() + k, 1);
    }
    if matches!(rig.gait, Gait::None | Gait::Idle) {
        let name = Gait::NAMES
            .iter()
            .find(|g| Some(&g.1) == goes.first())
            .map_or("walk", |g| g.0);
        n.params.insert("gait".into(), Param::Text(name.into()));
    }
    (n, paths)
}

impl Paths {
    /// How big it is `down` px further down the picture than where it is `size`
    /// big: our eyes see the ground from so high. False when that would be
    /// behind the horizon.
    fn nearer(&self, size: f64, down: f64) -> (f64, bool) {
        let (was, least) = (size.abs(), SMALLEST * size.abs());
        let is = was + down / self.eyes;
        (is.max(least).copysign(size), is >= least)
    }

    /// Where `a` has it go, from `here`, where that is at `t`.
    fn goal(&self, a: &Act, here: Spot, t: f64) -> Option<Spot> {
        let (from, was) = here;
        let v = a.to.as_ref()?.eval(t)?;
        let to = [*v.first()?, v.get(1).copied().unwrap_or(from[1])];
        let g = &a.going;
        let ground = place(g.ground.as_ref(), t).map(|p| p[1]);
        let stands = |size: f64| {
            let own = size.abs();
            let gap = |much: f64| a.apart.unwrap_or(much * self.tall) * own;
            Some(match g.stands {
                Stands::There => {
                    // (A step it goes up; what is higher than that is on a wall.)
                    let on = ground.filter(|y| y - to[1] > STEP * self.tall * own);
                    let at = [to[0], on.unwrap_or(to[1])];
                    let (d, short) = (sub(at, from), a.apart.unwrap_or(0.0) * own);
                    let much = (1.0 - short / length(d).max(1e-6)).clamp(0.0, 1.0);
                    add(from, [d[0] * much, d[1] * much])
                }
                // (Right before it.)
                Stands::Near => {
                    let near = a.apart.unwrap_or(self.near) * own;
                    [to[0], ground.map_or(from[1], |y| y - self.slope * near)]
                }
                Stands::Beside | Stands::With => {
                    let side = |k: usize| place(g.sides[k].as_ref(), t).map_or(to[0], |p| p[0]);
                    let (l, r) = (side(0).min(side(1)), side(0).max(side(1)));
                    let gap = gap(if g.stands == Stands::With { WITH } else { BESIDE });
                    let x = if from[0] <= 0.5 * (l + r) { l - gap } else { r + gap };
                    [x, ground.unwrap_or(to[1])]
                }
                Stands::Seat => match &self.begins_at(a) {
                    Some(b) => b.at(t, size)?,
                    None => to,
                },
            })
        };
        // (How big it is there: as it says; as its own size changes; else as
        // what comes nearer looks.)
        let its = self.starts.scale.as_ref().filter(|p| p.is_animated());
        let said = g.scale.as_ref().or(its).map(|p| gait::number(Some(p), t, was));
        if let Some(size) = said.filter(|s| s.abs() > 1e-3) {
            return Some((stands(size)?, size));
        }
        let mut size = was;
        for _ in 0..4 {
            size = self.nearer(was, stands(size)?[1] - from[1]).0;
        }
        Some((stands(size)?, size))
    }

    /// Before the seat `a` goes to.
    fn begins_at(&self, a: &Act) -> Option<Begins> {
        Some(Begins {
            on: Some(a.to.clone()?),
            under: a.going.ground.clone(),
            seat: true,
            ..self.starts.begins.clone()?
        })
    }

    /// The ways it goes, and when each thing that has it low ends.
    fn ways(&self) -> (Vec<Along>, Vec<f64>) {
        let (mut ways, mut ends): (Vec<Along>, Vec<f64>) = (Vec::new(), Vec::new());
        let mut free = f64::NEG_INFINITY;
        // What has it low, until it gets up to go.
        let mut low: Option<(f64, f64, f64)> = None;
        for turn in &self.turns {
            let (act, gait, pace, a) = match turn {
                Turn::Low { at, until, after } => {
                    low = Some((*at, *until, *after));
                    ends.push(*until);
                    continue;
                }
                Turn::Goes { act, gait, pace, does } => (*act, *gait, *pace, does),
            };
            let eases = trip::eases(gait);
            let here = |t: f64| ways.last().map_or_else(|| self.starts.at(t), |w: &Along| w.b);
            let mut gets_up = None;
            if let Some((at, until, after)) = low.take() {
                free = free.max(match until.is_finite() {
                    true => until + after,
                    false => {
                        gets_up = Some(after);
                        at.max(0.0) + after
                    }
                });
            }
            let g = &a.going;
            let takes = |from: f64, at: f64| {
                let here = here(from);
                let to = self.goal(a, here, at);
                trip::takes(to.map_or(0.0, |to| long(here, to, self.slope)), pace, eases)
            };
            let natural = |from: f64| (from, (0..4).fold(from, |at, _| from + takes(from, at)));
            let soon = free.max(0.0);
            let (from, at) = match (g.from, g.at, g.long) {
                (Some(from), Some(at), _) => (from, at),
                (None, Some(at), Some(long)) => (at - long, at),
                (Some(from), None, Some(long)) => (from.max(free), from.max(free) + long),
                (None, None, Some(long)) => (soon, soon + long),
                (None, Some(at), None) => ((0..4).fold(at, |from, _| (at - takes(from, at)).max(soon)), at),
                (Some(from), None, None) => natural(from.max(free)),
                (None, None, None) => natural(soon),
            };
            let from = from.max(free);
            let (from, at) = if at > from + 0.02 { (from, at) } else { natural(from) };
            if let (Some(after), Some(end)) = (gets_up, ends.last_mut()) {
                *end = from - after;
            }
            let is = here(from);
            free = at.max(from);
            if let Some(b) = self.goal(a, is, at).filter(|_| at > from) {
                ways.push(Along {
                    act,
                    gait,
                    from,
                    at,
                    eases,
                    a: is,
                    b,
                });
            }
        }
        // Where one goes straight on from another it doesn't stop.
        for k in 1..ways.len() {
            let (a, b) = (ways[k - 1], ways[k]);
            let way = |w: &Along| (w.b.0[1] - w.a.0[1]).signum();
            if b.from - a.at < 1e-6 && way(&a) == way(&b) {
                (ways[k - 1].eases[1], ways[k].eases[0]) = (0.0, 0.0);
            }
        }
        (ways, ends)
    }
}

impl Motion for Paths {
    /// How many ways, those, and when what has it low ends.
    fn at(&self, _: f64) -> Vec<f64> {
        crate::computed::alone(|| {
            let (ways, ends) = self.ways();
            let mut out = vec![ways.len() as f64];
            ways.iter().for_each(|w| w.write(&mut out));
            out.extend(ends);
            out
        })
    }

    /// (Asked for on the way to its own numbers: as far as that knows it stays
    /// where it is.)
    fn rest(&self, _: f64) -> Vec<f64> {
        let ends = self.turns.iter().filter_map(|turn| match turn {
            Turn::Low { until, .. } => Some(*until),
            Turn::Goes { .. } => None,
        });
        [0.0].into_iter().chain(ends).collect()
    }

    fn gives_way(&self) -> bool {
        true
    }
}

/// The ways that `v`, numbers of [`Paths`], say, and what comes after those.
fn read(v: &[f64]) -> (Vec<Along>, &[f64]) {
    let count = v.first().map_or(0, |n| *n as usize);
    let (ways, rest) = v.get(1..).unwrap_or_default().split_at(count * PER_WAY);
    (ways.chunks(PER_WAY).map(Along::read).collect(), rest)
}

/// Where it is at each moment.
struct Nears {
    paths: Arc<Shared>,
    starts: Starts,
    lows: usize,
    goes: usize,
}

impl Motion for Nears {
    /// Where it is, how big, its gait from when on, and when what has it low
    /// ends.
    fn at(&self, t: f64) -> Vec<f64> {
        let v = self.paths.at(0.0);
        let (ways, ends) = read(&v);
        let on = ways.iter().rposition(|w| w.from <= t);
        let (p, s) = match on {
            Some(k) => ways[k].spot(t),
            None => self.starts.at(ways.first().map_or(t, |w| w.from.min(t))),
        };
        let gait = |w: &Along| Gait::NAMES.iter().position(|g| g.1 == w.gait).unwrap_or(0) as f64;
        let mut out = vec![p[0], p[1], s];
        for k in 0..self.goes {
            let w = ways.get(k).or(ways.last());
            out.extend(w.map_or([0.0; 2], |w| [w.from, gait(w)]));
        }
        out.extend((0..self.lows).map(|k| ends.get(k).copied().unwrap_or(f64::INFINITY)));
        out
    }

    fn gives_way(&self) -> bool {
        true
    }
}

impl Rig {
    /// When what has it low ends because it sets off, seen from the front or
    /// from behind; none when it doesn't go anywhere.
    pub(super) fn leaves(&self, a: &Act) -> Option<f64> {
        let p = self.params.get(&format!("{ENDS}{}", a.name))?;
        p.eval(0.0)?.first().copied()
    }

    /// Its gait from each moment on, of one that is seen so by the figure that
    /// goes somewhere.
    pub(super) fn nears_so(&self) -> Option<Vec<(f64, Gait)>> {
        let told = self.params.get(GAITS)?.eval(0.0)?;
        let mut out: Vec<(f64, Gait)> = Vec::new();
        for w in told.chunks(2).filter(|w| w.len() == 2) {
            let gait = Gait::NAMES.get(w[1] as usize)?.1;
            if out.last().is_none_or(|g| g.1 != gait) {
                out.push((if out.is_empty() { f64::NEG_INFINITY } else { w[0] }, gait));
            }
        }
        Some(out).filter(|out| !out.is_empty() && out[0].1 != Gait::None)
    }

    /// The ways it goes that is seen from the front, or from behind.
    fn nears(&self) -> Vec<Along> {
        let paths = self.ways.as_ref().filter(|_| self.deep.is_some());
        paths.map_or_else(Vec::new, |p| read(&p.at(0.0)).0)
    }

    /// The same, for notes on them.
    pub(super) fn near_ways(&self) -> Vec<Went> {
        let of = |w: Along| Went {
            act: w.act,
            gait: w.gait,
            from: w.from,
            at: w.at,
            long: long(w.a, w.b, self.slope),
            eases: w.eases,
            px: length(sub(w.b.0, w.a.0)),
        };
        self.nears().into_iter().map(of).collect()
    }

    /// What looks wrong with which way it goes there, at moments it is seen.
    pub(super) fn near_notes(&self, seen: &[f64]) -> Vec<String> {
        let mut out = Vec::new();
        let shown = |w: &Along| seen.iter().any(|t| (w.from..=w.at).contains(t));
        for w in self.nears().iter().filter(|w| shown(w)) {
            let a = &self.acts[w.act];
            let (to, what) = (a.toward(), w.gait.goes());
            let d = sub(w.b.0, w.a.0);
            if length(d) < 0.05 * self.tall() * w.a.1.abs() {
                continue;
            }
            // (How far it goes ahead, as we see it.)
            let ahead = d[1] / self.slope;
            if d[0].abs() > 2.5 * ahead.abs() {
                out.push(format!(
                    "it {what} {to} to the side while it is seen {}: show the one that is drawn from the side for that",
                    if self.slope > 0.0 {
                        "from the front"
                    } else {
                        "from behind"
                    }
                ));
            } else if ahead < 0.0 {
                let (way, other) = match self.slope > 0.0 {
                    true => ("up the picture, away from us, while it faces us", "from behind"),
                    false => ("down the picture, toward us, with its back to us", "from the front"),
                };
                out.push(format!(
                    "it {what} {to} backwards: that is {way}. Show the one that is drawn {other}"
                ));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{close, spot};
    use super::super::view::tests::{facing, front};
    use super::*;

    /// Where it is, and how big.
    fn at(r: &Rig, t: f64) -> (P, f64) {
        let (at, size) = r.root(t);
        (at, size[1])
    }

    #[test]
    fn it_comes_nearer_and_gets_bigger_as_what_we_see_does() {
        let r = front(r#""position":[500,500]"#, r#"{"do":"walk","to":[560,800],"at":9}"#);
        let w = r.nears()[0];
        assert!(w.at == 9.0 && w.from > 2.0 && w.from < 7.0, "{w:?}");
        close([at(&r, 0.0).1, 0.0], [1.0, 0.0], 1e-9);
        close(at(&r, w.from).0, [500.0, 500.0], 1e-9);
        close(at(&r, 12.0).0, [560.0, 800.0], 1e-9);
        // What is as high as our eyes stays there.
        let eyes = EYES / TALL.0 * 157.0 / NECK;
        for t in [0.0, w.from + 1.0, 0.5 * (w.from + 9.0), 8.5, 9.0] {
            let (p, size) = at(&r, t);
            assert!((p[1] - eyes * size - (500.0 - eyes)).abs() < 1e-6, "{t}: {p:?} {size}");
        }
        // As far each second as it steps: its own px are the same.
        let own = |a: f64, b: f64| long(at(&r, a), at(&r, b), r.slope);
        let mid = 0.5 * (w.from + 9.0);
        assert!((own(mid - 1.0, mid) - own(mid, mid + 1.0)).abs() < 1e-6);
        // It says how big it is there; and from behind it goes away.
        let r = front(r#""position":[500,500]"#, r#"{"do":"walk","to":[500,800],"scale":1.4}"#);
        assert_eq!(at(&r, 60.0), ([500.0, 800.0], 1.4));
        let behind = r#""view":"behind","position":[500,800],"scale":2"#;
        let r = front(behind, r#"{"do":"walk","to":[500,560]}"#);
        let (p, size) = at(&r, 60.0);
        assert!(p == [500.0, 560.0] && size < 1.1 && size > 0.5, "{size}");
    }

    #[test]
    fn its_feet_stay_where_they_come_down_in_the_picture() {
        for (view, from, to) in [("front", 500.0, 900.0), ("behind", 900.0, 560.0)] {
            let params = format!(r#""view":"{view}","position":[500,{from}]"#);
            let r = front(&params, &format!(r#"{{"do":"walk","to":[540,{to}]}}"#));
            let (side, w) = (&r.deep.as_ref().unwrap().rig, r.nears()[0]);
            let mut steps = 0;
            for (leg, foot, x) in [("leg_l", "foot_l", -10.0), ("leg_r", "foot_r", 10.0)] {
                let b = side.bone(leg).unwrap();
                // Where its toes are as it stands on it.
                let mut on: Vec<f64> = Vec::new();
                for k in 0..((w.at + 0.5) * 120.0) as usize {
                    let t = k as f64 / 120.0;
                    if side.foot(b, t).1 {
                        on.push(spot(&r, foot, [x, 3.0], t)[1]);
                        continue;
                    }
                    if on.len() > 20 {
                        // (Its heel comes down first and goes up first: seen
                        // from behind that is lowest.)
                        let until = if view == "front" { 0.8 } else { 0.55 };
                        let flat = &on[on.len() / 4..(on.len() as f64 * until) as usize];
                        let (low, high) = flat
                            .iter()
                            .fold((f64::MAX, f64::MIN), |m, y| (m.0.min(*y), m.1.max(*y)));
                        assert!(high - low < 2.5, "{view} {foot} at {t}: {on:.1?}");
                        steps += 1;
                    }
                    on.clear();
                }
            }
            assert!(steps > 5, "{view}: {steps}");
        }
    }

    #[test]
    fn it_gets_up_first_and_sits_down_where_it_goes() {
        let acts =
            r#"{"do":"sit","to":[500,455]},{"do":"walk","to":[600,800],"from":3},{"do":"sit","to":[600,700],"at":14}"#;
        let r = front(r#""position":[500,500]"#, acts);
        let hips = |t: f64| {
            let (p, size) = at(&r, t);
            (p[1] - spot(&r, "hips", [0.0, -100.0], t)[1]) / size
        };
        let w = r.nears()[0];
        assert!(hips(1.0) < 70.0, "it sits: {}", hips(1.0));
        assert!(
            (w.from - 3.0).abs() < 1e-9 && (hips(3.0) - 100.0).abs() < 1.5,
            "it is up: {}",
            hips(3.0)
        );
        assert!(w.at < 13.0 && hips(16.0) < 70.0, "{w:?}, it sits: {}", hips(16.0));
        // Told no place, it begins before what it sits on.
        let (r, _) = facing("", acts);
        close(at(&r.unwrap(), 0.0).0, [500.0, 800.0], 1e-9);
    }

    #[test]
    fn it_walks_then_runs() {
        let acts = r#"{"do":"walk","to":[500,700]},{"do":"run","to":[500,1000]}"#;
        let r = front(r#""position":[500,500]"#, acts);
        let (w, side) = (r.nears(), &r.deep.as_ref().unwrap().rig);
        assert!(w[0].at == w[1].from && w[0].eases[1] == 0.0, "{w:?}");
        let gaits = side.nears_so().unwrap();
        assert_eq!(gaits, [(f64::NEG_INFINITY, Gait::Walk), (w[1].from, Gait::Run)]);
        let pace = |k: usize| long(w[k].a, w[k].b, r.slope) / (w[k].at - w[k].from);
        assert!(pace(1) > 1.7 * pace(0));
    }

    #[test]
    fn it_says_what_looks_wrong_with_where_it_goes() {
        let seen: Vec<f64> = (0..200).map(|k| k as f64 / 20.0).collect();
        let notes = |params: &str, act: &str| front(params, act).walk_notes(&seen);
        let at = r#""position":[500,500]"#;
        assert_eq!(notes(at, r#"{"do":"walk","to":[560,800]}"#), Vec::<String>::new());
        let hurries = notes(at, r#"{"do":"walk","to":[500,900],"at":2}"#);
        assert!(
            hurries.len() == 1 && hurries[0].contains("faster than anything walks"),
            "{hurries:?}"
        );
        let backwards = notes(at, r#"{"do":"walk","to":[500,400]}"#);
        assert!(
            backwards.len() == 1 && backwards[0].contains("from behind"),
            "{backwards:?}"
        );
        let aside = notes(at, r#"{"do":"walk","to":[900,510]}"#);
        assert!(
            aside.len() == 1 && aside[0].contains("drawn from the side"),
            "{aside:?}"
        );
        // A size to get to is said of one that comes nearer.
        let sideways = r#""view":"side","position":[500,500]"#;
        let (_, bad) = facing(sideways, r#"{"do":"walk","to":[900,500],"scale":2}"#);
        assert!(
            bad.len() == 1 && !bad[0].error && bad[0].why.contains("view"),
            "{bad:?}"
        );
    }
}
