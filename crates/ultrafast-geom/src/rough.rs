//! Rough edges: an outline moved about by a smooth random field, as if cut
//! or drawn by hand. The field is fixed in the shape's space, so shapes that
//! share an edge stay joined.

use kurbo::{BezPath, PathEl, Point};

/// Points an edge gets along one unevenness.
const PER_SIZE: f64 = 5.0;
/// The most points one outline gets.
const MOST: f64 = 40_000.0;

fn hash(x: i64, y: i64, k: u32) -> f64 {
    let mut h =
        (x as u32).wrapping_mul(0x9E37_79B9) ^ (y as u32).wrapping_mul(0x85EB_CA6B) ^ k.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    h as f64 / 4_294_967_295.0 * 2.0 - 1.0
}

/// Smooth noise, -1..1, one cell a unit.
fn noise(x: f64, y: f64, k: u32) -> f64 {
    let (ix, iy) = (x.floor(), y.floor());
    let ease = |f: f64| f * f * (3.0 - 2.0 * f);
    let (u, v) = (ease(x - ix), ease(y - iy));
    let (ix, iy) = (ix as i64, iy as i64);
    let row = |j: i64| hash(ix, iy + j, k) * (1.0 - u) + hash(ix + 1, iy + j, k) * u;
    row(0) * (1.0 - v) + row(1) * v
}

/// `path` with its edge moved up to about `amount` px, one unevenness every
/// `size` px. Another `seed` is another edge.
pub fn rough(path: &BezPath, amount: f64, size: f64, seed: u32) -> BezPath {
    let size = size.max(0.5);
    if amount <= 0.0 || !amount.is_finite() || !size.is_finite() {
        return path.clone();
    }
    // (Its lines are worked with one by one; what draws it says that it is too
    // large.)
    let tolerance = (size / 60.0).clamp(0.02, 0.5);
    if crate::geom::fits(path, tolerance, crate::geom::MOST_EDGE).is_err() {
        return path.clone();
    }
    let k = seed.wrapping_mul(2);
    let moved = |p: Point| {
        let (x, y) = (p.x / size, p.y / size);
        let of = |k: u32| noise(x, y, k) + 0.45 * noise(x * 2.3 + 7.0, y * 2.3 - 5.0, k.wrapping_add(101));
        Point::new(p.x + amount * of(k), p.y + amount * of(k + 1))
    };
    // Straight and curved pieces alike, in lines short enough to bend.
    let mut lines: Vec<PathEl> = Vec::new();
    kurbo::flatten(path.iter(), tolerance, |el| lines.push(el));
    let mut length = 0.0;
    let (mut at, mut start) = (Point::ZERO, Point::ZERO);
    for el in &lines {
        match *el {
            PathEl::MoveTo(p) => (at, start) = (p, p),
            PathEl::LineTo(p) => {
                length += at.distance(p);
                at = p;
            }
            PathEl::ClosePath => {
                length += at.distance(start);
                at = start;
            }
            _ => {}
        }
    }
    let step = (size / PER_SIZE).max(length / MOST).max(1e-3);
    let mut out = BezPath::new();
    let line = |from: Point, to: Point, out: &mut BezPath| {
        let n = (from.distance(to) / step).ceil().max(1.0) as usize;
        for i in 1..=n {
            out.line_to(moved(from.lerp(to, i as f64 / n as f64)));
        }
    };
    for el in lines {
        match el {
            PathEl::MoveTo(p) => {
                out.move_to(moved(p));
                (at, start) = (p, p);
            }
            PathEl::LineTo(p) => {
                line(at, p, &mut out);
                at = p;
            }
            PathEl::ClosePath => {
                if at.distance(start) > 1e-9 {
                    line(at, start, &mut out);
                }
                out.close_path();
                at = start;
            }
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurbo::Shape;

    fn square(x: f64) -> BezPath {
        kurbo::Rect::new(x, 0.0, x + 100.0, 100.0).to_path(0.1)
    }

    #[test]
    fn an_edge_is_uneven_and_stays_near() {
        let r = rough(&square(0.0), 6.0, 14.0, 1);
        let b = r.bounding_box();
        assert!(b.x0 > -10.0 && b.x1 < 110.0, "{b:?}");
        assert!((r.area().abs() - 10_000.0).abs() < 900.0, "{}", r.area());
        assert!(r.elements().len() > 100);
        assert_eq!(r.elements(), rough(&square(0.0), 6.0, 14.0, 1).elements());
        assert_ne!(r.elements(), rough(&square(0.0), 6.0, 14.0, 2).elements());
        assert_eq!(rough(&square(0.0), 0.0, 14.0, 1).elements(), square(0.0).elements());
    }

    #[test]
    fn shapes_that_share_an_edge_stay_joined() {
        let (a, b) = (rough(&square(0.0), 6.0, 14.0, 1), rough(&square(100.0), 6.0, 14.0, 1));
        // The shared edge's corners are the same points in both.
        let has = |p: &BezPath, q: Point| {
            p.elements()
                .iter()
                .any(|e| e.end_point().is_some_and(|x| x.distance(q) < 1e-9))
        };
        let corner = |p: &BezPath| p.elements().iter().filter_map(|e| e.end_point()).collect::<Vec<_>>();
        let shared = corner(&a).into_iter().filter(|q| has(&b, *q)).count();
        assert!(shared > 20, "{shared}");
    }

    #[test]
    fn far_larger_than_its_unevenness_it_is_not_endless() {
        let big = kurbo::Rect::new(0.0, 0.0, 1e6, 1e6).to_path(0.1);
        assert!(rough(&big, 5.0, 1.0, 1).elements().len() < 45_000);
    }
}
