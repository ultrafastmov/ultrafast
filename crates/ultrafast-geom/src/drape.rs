//! Cloth over legs: an outline drawn hanging straight from the hips, bent so
//! that its front goes with the leg that is further forward and its back with
//! the one behind, or hangs.

use crate::lap::Lap;
use kurbo::{BezPath, PathEl, Point, Vec2};

/// The numbers a drape is.
pub const NUMBERS: usize = 16;

/// Where cloth goes, in the px it is drawn in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Drape {
    /// Where the legs turn, as drawn.
    hip: Point,
    thigh: f64,
    /// Which way the front and the back of it go, above and below the knee:
    /// radians forward of straight down.
    front: [f64; 2],
    back: [f64; 2],
    /// 0..1, how much it is sat on: then its back goes with the legs too.
    sits: f64,
    /// Half the width of the hips, and how far the legs reach around their
    /// middle.
    half: f64,
    thick: f64,
    /// How far under the hips' joint the seat of what is sat in reaches: its
    /// back goes round that.
    under: f64,
    /// Of `thick`, what is left of it at the end of the cloth: what lies on
    /// the ground gets thinner.
    thins: f64,
    /// It stays on this side of the ground: x `n.x` + y `n.y` is at most `c`.
    ground: (Vec2, f64),
    /// 0..1, how much it follows at all.
    much: f64,
    /// 0..1, how much of it hangs free below the knees (a long skirt sat
    /// in): its drawn width comes back there, behind the legs all of it.
    falls: f64,
    /// Over legs that are seen from the front: then none of that says it.
    lap: Option<Lap>,
}

/// Points a thigh's length of an edge gets.
const FINE: f64 = 24.0;
/// How far around the hips, of a thigh's length, it bends there.
const BENDS: f64 = 0.3;
const MOST: f64 = 20_000.0;

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Even steps down a cloth, from a little over the hips on.
#[derive(Debug, Clone, Copy)]
struct Steps {
    from: f64,
    step: f64,
    n: usize,
}

impl Steps {
    /// `thigh`: how long that is, `deep`: how far down they go at least.
    fn new(thigh: f64, deep: f64) -> Steps {
        let (from, step) = (-BENDS * thigh, thigh / 40.0);
        let n = ((deep - from) / step).ceil().clamp(1.0, 400.0) as usize;
        Steps { from, step, n }
    }

    /// How far down they go.
    fn long(&self) -> f64 {
        self.from + self.step * self.n as f64
    }

    /// Past which of them what is `s` px down is, and how far on the way to the
    /// next.
    fn past(&self, s: f64) -> (usize, f64) {
        let x = ((s - self.from) / self.step).max(0.0);
        let i = (x as usize).min(self.n);
        (i, x - i as f64)
    }
}

/// The way one side of the cloth goes, as a curve from the hips down: places,
/// and the angle there, at even steps.
struct Curve {
    steps: Steps,
    at: Vec<(Point, f64)>,
    /// 0..1, how much it lies on a leg rather than hangs.
    on: f64,
}

impl Curve {
    fn new(d: &Drape, way: [f64; 2], steps: Steps, late: f64, early: f64) -> Curve {
        // It bends over some of its length at the hips (`late` px lower) and
        // the knees (`early` px sooner); sharply only where it lies on a leg.
        let on = d.sits.max(smooth(way[0].abs() / 1.2));
        let (b, k) = (BENDS * d.thigh, (0.5 - 0.34 * on) * d.thigh);
        let knee = d.thigh - early;
        let angle = |s: f64| {
            way[0] * smooth((s - late + b) / (2.0 * b)) + (way[1] - way[0]) * smooth((s - knee + k) / (2.0 * k))
        };
        let Steps { from, step, n } = steps;
        let mut p = Point::new(d.hip.x, d.hip.y - b);
        let mut at = Vec::with_capacity(n + 1);
        for i in 0..=n {
            let s = from + step * i as f64;
            at.push((p, angle(s)));
            let a = angle(s + step / 2.0);
            p += step * Vec2::new(a.sin(), a.cos());
        }
        let on = smooth(way[0].abs() / 1.2);
        Curve { steps, at, on }
    }

    /// Where it is, and its angle there: past one of its steps, and so far on the
    /// way to the next ([`Steps::past`]).
    fn at(&self, (i, f): (usize, f64)) -> (Point, f64) {
        let a = self.at[i];
        let Some(b) = self.at.get(i + 1) else {
            let over = f * self.steps.step;
            return (a.0 + over * Vec2::new(a.1.sin(), a.1.cos()), a.1);
        };
        (a.0.lerp(b.0, f), a.1 + (b.1 - a.1) * f)
    }
}

/// The lines of cloth, and what is the same of where each of their points goes
/// whichever way the legs do: worked out once for as long as only these move.
#[derive(Debug)]
pub struct Cloth {
    /// What it was worked out for (see [`Drape::stays`]).
    of: [u64; 9],
    lines: Vec<Line>,
    points: Vec<Hung>,
    /// Those down to its end, and how far forward it is at its top.
    steps: Steps,
    waist: f64,
}

/// What a path is made of, once it has no curves; the first two have a point.
#[derive(Debug, Clone, Copy)]
enum Line {
    From,
    To,
    Close,
}

/// A point of cloth.
#[derive(Debug, Clone, Copy)]
struct Hung {
    /// As drawn.
    at: Point,
    /// Where on both sides' curves it is ([`Steps::past`]); none above them.
    past: Option<(usize, f64)>,
    /// 0..1, which side's it is: that of the leg behind, or of the one in front.
    side: f64,
    /// How far a leg that lifts all of it moves it, the one in front and the one
    /// behind.
    lifts: [f64; 2],
}

/// `x` px beside a leg is so far around it, `most` px at the most.
fn close(x: f64, most: f64) -> f64 {
    x.signum() * most * (1.0 - (-x.abs() / most).exp())
}

impl Drape {
    pub fn of(n: &[f64]) -> Option<Drape> {
        let [
            hx,
            hy,
            thigh,
            f0,
            f1,
            b0,
            b1,
            sits,
            half,
            thick,
            nx,
            ny,
            c,
            much,
            falls,
            under,
        ] = *n.first_chunk::<NUMBERS>()?;
        let all = n.iter().all(|v| v.is_finite());
        let (lap, much) = match thigh < 0.0 {
            true => Lap::of(n.first_chunk()?).map(|(lap, much)| (Some(lap), much))?,
            false => (None, much),
        };
        let (thigh, half) = if lap.is_some() { (-thigh, 1.0) } else { (thigh, half) };
        (all && thigh > 0.0 && half > 0.0 && much > 0.0).then_some(Drape {
            hip: Point::new(hx, hy),
            thigh,
            front: [f0, f1],
            back: [b0, b1],
            sits: sits.clamp(0.0, 1.0),
            half,
            thick,
            under: under.max(thick),
            // (Cloth that lies says how thick it ends, below 0.)
            thins: if under < 0.0 {
                (-under / thick.max(1e-9)).min(1.0)
            } else {
                1.0
            },
            ground: (Vec2::new(nx, ny), c),
            much: much.min(1.0),
            falls: falls.clamp(0.0, 1.0),
            lap,
        })
    }

    /// The same for cloth that only the light sees (nothing of it is drawn):
    /// where the drawn cloth lies on the ground, that goes on a little way
    /// below, and what is drawn ends there in a thin shade.
    pub fn unseen(mut self) -> Drape {
        self.ground.1 += 0.42 * self.thick;
        self.lap = self.lap.map(|lap| lap.lower(0.42));
        self
    }

    /// How much sooner than the knees the back of a long skirt sat in leaves
    /// the thighs to fall: it hangs from the front of the seat, filling the
    /// space under them, as a skirt does (not round the legs, as trousers).
    fn early(&self) -> f64 {
        0.45 * self.thigh * self.falls * self.sits
    }

    /// The numbers that say what a [`Cloth`] is; the others say which way the legs
    /// go.
    fn stays(&self) -> [u64; 9] {
        let (hip, own) = (self.hip, |v: f64| if self.lap.is_some() { -1.0 } else { v });
        [
            hip.x,
            hip.y,
            self.thigh,
            own(self.sits),
            own(self.half),
            own(self.thick),
            own(self.under),
            own(self.thins),
            own(self.falls),
        ]
        .map(f64::to_bits)
    }

    /// What of a point of cloth stays, on curves with these `steps`.
    fn hung(&self, p: Point, steps: &Steps) -> Hung {
        let (x, down) = (p.x - self.hip.x, p.y - self.hip.y);
        let mut out = Hung {
            at: p,
            past: None,
            side: 0.0,
            lifts: [0.0; 2],
        };
        if self.lap.is_some() || down <= steps.from {
            return out;
        }
        // Which leg's it is: all of it is one or the other's by the hems.
        let half = self.half + 0.1 * down.max(0.0);
        out.side = smooth((x / half + 1.0) / 2.0);
        out.past = Some(steps.past(down));
        // Around the curve, close to a leg that lifts it.
        let t = self.thigh;
        let past = (down - t) / (steps.long() - t).max(0.2 * t);
        let thin = 1.0 - (1.0 - self.thins) * smooth(past);
        out.lifts = [0.0, self.sits].map(|sat| {
            // (Its seat keeps its width; past a knee it falls.)
            let (most, lies) = match x > 0.0 {
                true => (
                    (1.35 + 0.3 * self.falls - 0.5 * smooth((down - 0.7 * t) / (0.5 * t))) * self.thick,
                    smooth(down / (0.5 * t) + 0.5),
                ),
                false => (
                    1.1 * (self.thick + (self.under - self.thick) * sat),
                    smooth(down / (0.6 * t)),
                ),
            };
            // (What lies on the ground is as wide as it is drawn above it.)
            let lies = match self.thins < 1.0 {
                true => smooth((down / t - 0.7) / 0.3),
                false => lies,
            };
            // (Hanging free below the knees, as much as it does: its back from
            // where it leaves the seat.)
            let early = if x > 0.0 { 0.0 } else { self.early() };
            let free = self.falls * smooth((down - 0.95 * t + early) / (0.4 * t)) * if x > 0.0 { 0.4 } else { 0.85 };
            let lies = lies * (1.0 - free);
            (close(x, most * thin) - x) * lies
        });
        out
    }

    /// Where a point of the cloth goes. `waist`: how far forward the cloth is at
    /// its top.
    fn moved(&self, h: &Hung, front: &Curve, back: &Curve, waist: f64) -> Point {
        let p = h.at;
        let Some(past) = h.past else { return p };
        let (x, down) = (p.x - self.hip.x, p.y - self.hip.y);
        let around = |curve: &Curve, lifts: f64, sat: f64| {
            let (c, a) = curve.at(past);
            let e = x + lifts * curve.on.max(sat);
            c + e * Vec2::new(a.cos(), -a.sin())
        };
        let a = around(front, h.lifts[0], 0.0);
        let b = around(back, h.lifts[1], self.sits);
        let mut q = b.lerp(a, h.side);
        // (Over a lap, the front of it goes down from the waist until it meets
        // that, and along it: inside the bend it would go up and back into a
        // fold, and show what is behind it there.)
        let lap = smooth((self.front[0] - 0.6) / 0.5);
        if x > 0.0 && lap > 0.0 {
            let lap = lap * (1.0 - smooth((down / self.thigh - 0.35) / 0.3));
            let (sin, cos) = self.front[0].sin_cos();
            let up = Vec2::new(cos, -sin);
            let lies = close(x, (1.35 + 0.3 * self.falls) * self.thick);
            let over = (q - self.hip).dot(up) - (p - self.hip).dot(up).max(lies);
            q -= lap * over.max(0.0) * up;
            q.x += lap * (p.x.min(waist) - q.x).max(0.0);
        }
        // Not into the ground.
        let (n, c) = self.ground;
        let over = n.x * q.x + n.y * q.y - c;
        let q = match over > 0.0 {
            true => q - over * n,
            false => q,
        };
        p.lerp(q, self.much)
    }

    /// `path`, hanging so.
    pub fn over(&self, path: &BezPath) -> BezPath {
        match Cloth::of(self, path) {
            Some(cloth) => self.hang(&cloth),
            None => path.clone(),
        }
    }

    /// `cloth`, hanging so: it is for this ([`Cloth::is_for`]).
    pub fn hang(&self, cloth: &Cloth) -> BezPath {
        // (A skirt sat in is sat on: its back goes down to the seat first.)
        let late = (0.3 * self.thigh * self.falls).max(self.under - self.thick) * self.sits;
        let (front, back) = (
            Curve::new(self, self.front, cloth.steps, 0.0, 0.0),
            Curve::new(self, self.back, cloth.steps, late, self.early()),
        );
        let mut points = cloth.points.iter().map(|h| match &self.lap {
            Some(lap) => h.at.lerp(lap.moved(h.at), self.much),
            None => self.moved(h, &front, &back, cloth.waist),
        });
        let mut next = || points.next().expect("a point for each");
        let lines = cloth.lines.iter().map(|l| match l {
            Line::From => PathEl::MoveTo(next()),
            Line::To => PathEl::LineTo(next()),
            Line::Close => PathEl::ClosePath,
        });
        BezPath::from_vec(lines.collect())
    }
}

impl Cloth {
    /// `path` as cloth that `d` hangs; none when it is too large to.
    pub fn of(d: &Drape, path: &BezPath) -> Option<Cloth> {
        let tolerance = (d.thigh / 2000.0).clamp(0.01, 0.25);
        // (Its lines are worked with one by one; what draws it says that it is
        // too large.)
        crate::geom::fits(path, tolerance, crate::geom::MOST_EDGE).ok()?;
        let mut lines: Vec<PathEl> = Vec::new();
        kurbo::flatten(path.iter(), tolerance, |el| lines.push(el));
        let (mut length, mut low, mut high) = (0.0, d.hip.y, d.hip.y);
        let (mut at, mut start) = (Point::ZERO, Point::ZERO);
        for el in &lines {
            match *el {
                PathEl::MoveTo(p) => {
                    (at, start) = (p, p);
                    (low, high) = (low.max(p.y), high.min(p.y));
                }
                PathEl::LineTo(p) => {
                    length += at.distance(p);
                    (low, high) = (low.max(p.y), high.min(p.y));
                    at = p;
                }
                PathEl::ClosePath => {
                    length += at.distance(start);
                    at = start;
                }
                _ => {}
            }
        }
        let steps = Steps::new(d.thigh, low - d.hip.y + d.thigh / 10.0);
        // (Its top: what is above where it starts to bend, or its first bit.)
        let top = high.max(d.hip.y + steps.from) + 0.05 * d.thigh;
        let waist = lines.iter().filter_map(|el| match *el {
            PathEl::MoveTo(p) | PathEl::LineTo(p) if p.y <= top => Some(p.x),
            _ => None,
        });
        let mut out = Cloth {
            of: d.stays(),
            lines: Vec::new(),
            points: Vec::new(),
            steps,
            waist: waist.fold(d.hip.x, f64::max),
        };
        let step = (d.thigh / FINE).max(length / MOST).max(1e-3);
        let line = |out: &mut Cloth, from: Point, to: Point| {
            let n = (from.distance(to) / step).ceil().max(1.0) as usize;
            for i in 1..n {
                out.put(d, Line::To, from.lerp(to, i as f64 / n as f64));
            }
            // (There to the last bit: a line that ends where it began has none
            // of no length at all to close it.)
            out.put(d, Line::To, to);
        };
        for el in lines {
            match el {
                PathEl::MoveTo(p) => {
                    (at, start) = (p, p);
                    out.put(d, Line::From, p);
                }
                PathEl::LineTo(p) => {
                    line(&mut out, at, p);
                    at = p;
                }
                PathEl::ClosePath => {
                    if at != start {
                        line(&mut out, at, start);
                    }
                    out.lines.push(Line::Close);
                    at = start;
                }
                _ => {}
            }
        }
        Some(out)
    }

    fn put(&mut self, d: &Drape, line: Line, to: Point) {
        self.lines.push(line);
        self.points.push(d.hung(to, &self.steps));
    }

    /// Whether what is known of it is so for `d`, too.
    pub fn is_for(&self, d: &Drape) -> bool {
        self.of == d.stays()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurbo::Shape;

    /// Sat on: thighs of 70 px level, shins straight down, the hips' joint at
    /// the origin.
    fn seated() -> Drape {
        let (ahead, down) = (std::f64::consts::FRAC_PI_2, 0.0);
        let n = [
            0.0, 0.0, 70.0, ahead, down, ahead, down, 1.0, 28.0, 18.0, 0.0, 1.0, 1000.0, 1.0, 0.0, 18.0,
        ];
        Drape::of(&n).unwrap()
    }

    #[test]
    fn the_front_of_a_waist_meets_the_lap_without_a_fold() {
        // (As wide as the body at its waist; a hoop's skirt, much wider below.)
        for wide in [44.0, 90.0] {
            let cloth = BezPath::from_svg(&format!("M-38 -32H40L{wide} 60H-{wide}Z")).unwrap();
            let q = seated().over(&cloth);
            let at = |x: f64, y: f64| q.winding(Point::new(x, y)) != 0;
            // Straight down from the waist there is cloth until the lap, and
            // nothing stands out over that.
            for y in [-30.0, -26.0, -22.0, -18.0, -10.0] {
                assert!(at(38.5, y), "{wide}: nothing at 38.5 {y}");
            }
            let lap = (44..56).map(|x| (-40..20).find(|y| at(x as f64, *y as f64)).unwrap());
            for (x, y) in (44..56).zip(lap) {
                assert!((-25..=-12).contains(&y), "{wide}: the lap is at {y} over {x}");
            }
        }
    }

    /// Cloth that lies on the ground goes on below it for the light, by a part
    /// of how thick a leg is, and hangs no other way.
    #[test]
    fn unseen_cloth_goes_a_little_into_the_ground() {
        let mut n = [0.0; NUMBERS];
        // (Hanging straight down, the ground 60 px under the hips.)
        n[..3].copy_from_slice(&[0.0, 0.0, 70.0]);
        n[8..14].copy_from_slice(&[20.0, 10.0, 0.0, 1.0, 60.0, 1.0]);
        let d = Drape::of(&n).unwrap();
        let skirt = BezPath::from_svg("M-20 -10L20 -10L24 100L-24 100Z").unwrap();
        let (seen, unseen) = (d.over(&skirt).bounding_box(), d.unseen().over(&skirt).bounding_box());
        assert!((seen.y1 - 60.0).abs() < 1e-6, "{seen:?}");
        assert!((unseen.y1 - 64.2).abs() < 1e-6, "{unseen:?}");
        assert!((seen.x0 - unseen.x0).abs() < 0.5 && (seen.y0 - unseen.y0).abs() < 1e-6);
    }
}
