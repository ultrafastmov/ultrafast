//! Cloth over the legs of a figure that is seen from the front, or from
//! behind: an outline drawn hanging straight from the hips, bent so that each
//! side of it goes with the leg on that side as far as the knee, over what lies
//! between them, and falls from there to the ground.

use crate::drape::NUMBERS;
use kurbo::{Point, Vec2};

/// Where cloth goes over two legs, in the px it is drawn in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Lap {
    /// Between its legs, the height of its hips, a thigh's length, and how far
    /// from the middle its legs are drawn at the hips and the knees.
    mid: f64,
    hip: f64,
    thigh: f64,
    legs: [f64; 2],
    /// Where the knees look to be, the left one and the right one, and how much
    /// lower what is between them is.
    knees: [Point; 2],
    bulge: f64,
    /// How long what is past the knees looks, of its length.
    falls: f64,
    /// The height of the ground under the knees, and under what is between.
    ground: [f64; 2],
    /// How far a leg reaches around its middle.
    thick: f64,
    /// How much shorter what is above its hips looks (it leans toward us, or
    /// away), 0..1.
    leans: f64,
}

/// Of a thigh, over how much of it cloth bends at the hips and the knees.
const HIPS: f64 = 0.15;
const KNEES: f64 = 0.16;

fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// How far along a thigh what is drawn `s` down it is: 0 at the hips, 1 at the
/// knee, coming to both softly.
fn along(s: f64) -> f64 {
    if s < HIPS {
        let s = (s + HIPS).max(0.0);
        s * s / (4.0 * HIPS)
    } else if s > 1.0 - KNEES {
        let s = (1.0 + KNEES - s).max(0.0);
        1.0 - s * s / (4.0 * KNEES)
    } else {
        s
    }
}

impl Lap {
    /// Of the numbers of a drape whose thigh is below 0, with how much it goes
    /// so.
    pub fn of(n: &[f64; NUMBERS]) -> Option<(Lap, f64)> {
        // (Between the legs, the hips; the thigh, below 0; how far from the
        // middle the legs are at both ends; the knees; what is between those,
        // what is past them; the ground; how much; how thick a leg is.)
        let at = |k: usize| Point::new(n[k], n[k + 1]);
        let much = n[13];
        let lap = Lap {
            mid: n[0],
            hip: n[1],
            thigh: -n[2],
            legs: [n[3], n[4]],
            knees: [at(5), at(7)],
            bulge: n[9],
            falls: n[10],
            ground: [n[11], n[12]],
            thick: n[14],
            leans: n[15].clamp(0.0, 1.0),
        };
        let good = lap.legs.iter().all(|x| *x > 0.0) && lap.thick > 0.0 && much > 0.0;
        good.then_some((lap, much.min(1.0)))
    }

    /// The same with the ground so much lower.
    pub fn lower(mut self, by: f64) -> Lap {
        self.ground = self.ground.map(|y| y + by * self.thick);
        self
    }

    /// How far the leg on a side is turned out (radians), as it looks.
    fn turns(&self, side: usize) -> f64 {
        let out = if side == 0 { -1.0 } else { 1.0 };
        let d = self.knees[side] - Point::new(self.mid + out * self.legs[0], self.hip);
        // (One that points at us is seen from its end: nothing turns.)
        let seen = smooth((d.hypot() / self.thigh - 0.35) / 0.4);
        let drawn = (self.legs[1] - self.legs[0]).atan2(self.thigh);
        seen * ((out * d.x).atan2(d.y) - drawn)
    }

    /// 0..1, how much the thigh on a side points at us, or away.
    fn points(&self, side: usize) -> f64 {
        let out = if side == 0 { -1.0 } else { 1.0 };
        let d = self.knees[side] - Point::new(self.mid + out * self.legs[0], self.hip);
        smooth((0.85 - d.hypot() / self.thigh) / 0.4)
    }

    /// Where cloth over a knee bends: round it, when that is to the side.
    fn round(&self, side: usize) -> Point {
        let out = if side == 0 { -1.0 } else { 1.0 };
        let d = self.knees[side] - Point::new(self.mid + out * self.legs[0], self.hip);
        let past = 0.6 * self.thick * smooth(self.turns(side).abs() / 0.9);
        self.knees[side] + past / d.hypot().max(1e-9) * d
    }

    /// Where a point of the cloth goes.
    pub fn moved(&self, p: Point) -> Point {
        let s = (p.y - self.hip) / self.thigh;
        // What is above its hips goes with its trunk.
        let up = self.leans * (self.hip - p.y).max(0.0);
        if s <= -HIPS {
            return p + Vec2::new(0.0, up);
        }
        let far = along(s);
        let out = if p.x < self.mid { -1.0 } else { 1.0 };
        // Which way between its legs, -1..1, and how far beyond the one on its
        // side.
        let off = (p.x - self.mid).abs();
        let leg = self.legs[0] + (self.legs[1] - self.legs[0]) * far;
        let (way, beyond) = (out * (off / leg).min(1.0), (off - leg).max(0.0));
        let middle = 1.0 - way * way;
        let from = Point::new(self.mid + way * self.legs[0], self.hip);
        let to = [0, 1].map(|k| self.round(k));
        let mut to = to[0].lerp(to[1], 0.5 * (way + 1.0));
        to.y += self.bulge * middle;
        let mut q = from.lerp(to, far);
        let past = if s > 0.5 { s - far } else { 0.0 };
        q.y += up + self.thigh * if s > 0.5 { past * self.falls } else { s - far };
        // Beyond its leg it goes round that: a thigh that lies to the side has
        // over it what is at its side as it stands, and beside one that points
        // at us it hangs down.
        if beyond > 0.0 {
            let side = usize::from(out > 0.0);
            let turns = self.turns(side);
            let k = 0.22;
            let there = smooth((s + HIPS) / (3.0 * HIPS)) * (1.0 - smooth((s - 1.0 + k) / (2.0 * k)));
            let lies = smooth(turns.abs() / 0.9) * smooth(s / 0.35);
            let close = 1.15 * self.thick * (1.0 - (-beyond / (0.4 * self.thick)).exp());
            let e = beyond + (close - beyond) * lies;
            let a = turns * there;
            q += e * Vec2::new(out * a.cos(), -a.sin());
            let (over, most) = ((beyond - self.thick).max(0.0), 0.5 * self.thick);
            let hangs = self.points(side) * (1.0 - lies) * smooth(s / 0.3) * most * (1.0 - (-over / most).exp());
            q += hangs * Vec2::new(-0.7 * out, 0.6);
        }
        // What is longer than that lies on the ground, a little further out.
        let ground = self.ground[0] + (self.ground[1] - self.ground[0]) * middle;
        let over = q.y - ground;
        if over > 0.0 {
            q.y = ground;
            q.x += way * (0.35 * over).min(0.3 * self.thigh);
        }
        q
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hips at the origin, thighs of 80 px, legs 20 px from the middle; its
    /// knees where they are said.
    fn lap(knees: [[f64; 2]; 2], bulge: f64, ground: f64) -> Lap {
        let [[lx, ly], [rx, ry]] = knees;
        let n = [
            0.0, 0.0, -80.0, 20.0, 22.0, lx, ly, rx, ry, bulge, 1.0, ground, ground, 1.0, 12.0, 0.0,
        ];
        Lap::of(&n).unwrap().0
    }

    fn near(a: Point, b: [f64; 2], by: f64) {
        assert!(a.distance(Point::new(b[0], b[1])) < by, "{a:?} {b:?}");
    }

    #[test]
    fn cloth_over_legs_that_stand_is_as_drawn() {
        let stands = lap([[-22.0, 80.0], [22.0, 80.0]], 0.0, 1000.0);
        for x in [-60.0, -22.0, -5.0, 0.0, 17.0, 48.0] {
            for y in [-40.0, -8.0, 3.0, 40.0, 75.0, 90.0, 160.0] {
                near(stands.moved(Point::new(x, y)), [x, y], 1e-9);
            }
        }
    }

    #[test]
    fn it_lies_over_a_lap_and_falls_from_the_knees() {
        // (On a chair: its knees 24 px lower in the picture, a little apart.)
        let sat = lap([[-32.0, 24.0], [32.0, 24.0]], 0.0, 100.0);
        near(sat.moved(Point::new(22.0, 80.0 * 1.5)), [32.0, 64.0], 1e-6);
        near(sat.moved(Point::new(0.0, 80.0 * 1.5)), [0.0, 64.0], 1e-6);
        // Its hem ends at the ground.
        assert!((sat.moved(Point::new(0.0, 200.0)).y - 100.0).abs() < 1e-9);
        // It goes down all the way.
        let y = |y: f64| sat.moved(Point::new(30.0, y)).y;
        for k in -30..110 {
            assert!(y(k as f64 + 1.0) >= y(k as f64) - 1e-9, "{k}");
        }
    }

    #[test]
    fn it_goes_over_a_thigh_that_lies_to_the_side() {
        // (On the ground, its legs crossed.)
        let sat = lap([[-82.0, 8.0], [82.0, 8.0]], 12.0, 24.0);
        // What was at its side is over the thigh now, no higher than cloth on a
        // leg is.
        let over = sat.moved(Point::new(50.0, 48.0));
        assert!(over.x > 45.0 && (-18.0..-2.0).contains(&over.y), "{over:?}");
        // And round the knee down to the ground.
        let end = sat.moved(Point::new(50.0, 120.0));
        assert!(end.x > 85.0 && (end.y - 24.0).abs() < 1e-9, "{end:?}");
        // The same on the other side.
        let other = sat.moved(Point::new(-50.0, 48.0));
        near(other, [-over.x, over.y], 1e-9);
    }
}
