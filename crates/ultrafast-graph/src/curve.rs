use crate::Time;
use serde::{Deserialize, Deserializer, Serialize};

/// One keyframe. `ease` shapes the segment that starts at this key.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(from = "WrittenKey", into = "WrittenKey")]
pub struct Key {
    pub t: f64,
    /// A number, a vector, or a `#rrggbb[aa]` color (as 0..1 components).
    pub v: Vec<f64>,
    pub ease: Ease,
    /// Shapes the segment that ends at this key (after the `ease` of the key
    /// before it, when both are set).
    pub ease_in: Ease,
    /// The cue `t` is written as (`t` is 0 until flattening reads it).
    pub cue: Option<Box<str>>,
}

/// A key as it is written: an object, or a list in this order.
#[derive(Serialize, Deserialize)]
struct WrittenKey {
    t: Time,
    #[serde(deserialize_with = "key_value")]
    v: Vec<f64>,
    #[serde(default, deserialize_with = "ease_value")]
    ease: Ease,
    #[serde(default, deserialize_with = "ease_value", skip_serializing_if = "is_linear")]
    ease_in: Ease,
}

fn is_linear(e: &Ease) -> bool {
    *e == Ease::Linear
}

impl From<WrittenKey> for Key {
    fn from(k: WrittenKey) -> Self {
        let (t, cue) = match k.t {
            Time::At(t) => (t, None),
            Time::Cue(c) => (0.0, Some(c.into_boxed_str())),
        };
        Key {
            t,
            v: k.v,
            ease: k.ease,
            ease_in: k.ease_in,
            cue,
        }
    }
}

impl From<Key> for WrittenKey {
    fn from(k: Key) -> Self {
        WrittenKey {
            t: k.time(),
            v: k.v,
            ease: k.ease,
            ease_in: k.ease_in,
        }
    }
}

impl Key {
    /// Its time as it is written.
    pub fn time(&self) -> Time {
        match &self.cue {
            Some(c) => Time::Cue(c.to_string()),
            None => Time::At(self.t),
        }
    }
}

/// An ease: a name (`out_cubic`, `out_back`, `spring`, ...),
/// `{"bezier": [x1, y1, x2, y2]}` or `{"spring": [damping, cycles]}`.
fn ease_value<'de, D: Deserializer<'de>>(d: D) -> Result<Ease, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum E {
        Name(String),
        Bezier { bezier: [f64; 4] },
        Spring { spring: Vec<f64> },
    }
    Ok(match E::deserialize(d)? {
        E::Name(n) if n == "spring" => Ease::Spring(0.45, 2.0),
        E::Name(n) => Ease::deserialize(serde::de::value::StrDeserializer::<D::Error>::new(&n)).map_err(|_| {
            serde::de::Error::custom(format!(
                "unknown ease `{n}` (linear, hold, in/out/in_out + quad, cubic, sine, expo, back; out_elastic, out_bounce, strike, spring, or {{\"bezier\": [x1, y1, x2, y2]}})"
            ))
        })?,
        E::Bezier { bezier: [a, b, c, e] } => Ease::Bezier(a, b, c, e),
        E::Spring { spring } => Ease::Spring(spring.first().copied().unwrap_or(0.45), spring.get(1).copied().unwrap_or(2.0)),
    })
}

fn key_value<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum V {
        One(f64),
        Many(Vec<f64>),
        Hex(String),
    }
    match V::deserialize(d)? {
        V::One(x) => Ok(vec![x]),
        V::Many(v) => Ok(v),
        V::Hex(s) => {
            let h = s.strip_prefix('#').unwrap_or(&s);
            let byte = |i: usize| {
                h.get(i..i + 2)
                    .and_then(|b| u8::from_str_radix(b, 16).ok())
                    .map(|b| b as f64 / 255.0)
            };
            let parsed = match h.len() {
                6 => (0..3)
                    .map(|k| byte(k * 2))
                    .chain([Some(1.0)])
                    .collect::<Option<Vec<f64>>>(),
                8 => (0..4).map(|k| byte(k * 2)).collect(),
                _ => None,
            };
            parsed
                .ok_or_else(|| serde::de::Error::custom(format!("key value `{s}` is not a number, list or #hex color")))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ease {
    #[default]
    Linear,
    Hold,
    InQuad,
    OutQuad,
    InOutQuad,
    InCubic,
    OutCubic,
    InOutCubic,
    /// CSS-style cubic bezier with control points (x1, y1, x2, y2).
    Bezier(f64, f64, f64, f64),
    InSine,
    OutSine,
    InOutSine,
    InExpo,
    OutExpo,
    InOutExpo,
    /// Overshoots the target, then settles.
    OutBack,
    /// Pulls back before leaving.
    InBack,
    InOutBack,
    OutElastic,
    OutBounce,
    /// Pulls back, hits past the target, recovers: a blow, a throw, a stamp.
    Strike,
    /// A damped spring that reaches the target by the next key:
    /// (damping ratio, oscillations within the segment). `"spring"` alone is
    /// (0.45, 2).
    Spring(f64, f64),
}

impl Ease {
    pub fn apply(self, u: f64) -> f64 {
        let u = u.clamp(0.0, 1.0);
        match self {
            Ease::Linear => u,
            Ease::Hold => 0.0,
            Ease::InQuad => u * u,
            Ease::OutQuad => 1.0 - (1.0 - u) * (1.0 - u),
            Ease::InOutQuad => {
                if u < 0.5 {
                    2.0 * u * u
                } else {
                    1.0 - (-2.0 * u + 2.0).powi(2) / 2.0
                }
            }
            Ease::InCubic => u * u * u,
            Ease::OutCubic => 1.0 - (1.0 - u).powi(3),
            Ease::InOutCubic => {
                if u < 0.5 {
                    4.0 * u * u * u
                } else {
                    1.0 - (-2.0 * u + 2.0).powi(3) / 2.0
                }
            }
            Ease::Bezier(x1, y1, x2, y2) => bezier(u, x1, y1, x2, y2),
            Ease::InSine => 1.0 - (u * std::f64::consts::FRAC_PI_2).cos(),
            Ease::OutSine => (u * std::f64::consts::FRAC_PI_2).sin(),
            Ease::InOutSine => -((std::f64::consts::PI * u).cos() - 1.0) / 2.0,
            Ease::InExpo => {
                if u <= 0.0 {
                    0.0
                } else {
                    2f64.powf(10.0 * u - 10.0)
                }
            }
            Ease::OutExpo => {
                if u >= 1.0 {
                    1.0
                } else {
                    1.0 - 2f64.powf(-10.0 * u)
                }
            }
            Ease::InOutExpo => match u {
                u if u <= 0.0 => 0.0,
                u if u >= 1.0 => 1.0,
                u if u < 0.5 => 2f64.powf(20.0 * u - 10.0) / 2.0,
                u => (2.0 - 2f64.powf(-20.0 * u + 10.0)) / 2.0,
            },
            Ease::OutBack => {
                let (c1, c3) = (1.70158, 2.70158);
                1.0 + c3 * (u - 1.0).powi(3) + c1 * (u - 1.0).powi(2)
            }
            Ease::InBack => {
                let (c1, c3) = (1.70158, 2.70158);
                c3 * u * u * u - c1 * u * u
            }
            Ease::InOutBack => {
                let c2 = 1.70158 * 1.525;
                if u < 0.5 {
                    ((2.0 * u).powi(2) * ((c2 + 1.0) * 2.0 * u - c2)) / 2.0
                } else {
                    ((2.0 * u - 2.0).powi(2) * ((c2 + 1.0) * (u * 2.0 - 2.0) + c2) + 2.0) / 2.0
                }
            }
            Ease::OutElastic => {
                if u <= 0.0 || u >= 1.0 {
                    u
                } else {
                    2f64.powf(-10.0 * u) * ((u * 10.0 - 0.75) * (2.0 * std::f64::consts::PI / 3.0)).sin() + 1.0
                }
            }
            Ease::OutBounce => {
                let (n1, d1) = (7.5625, 2.75);
                if u < 1.0 / d1 {
                    n1 * u * u
                } else if u < 2.0 / d1 {
                    let v = u - 1.5 / d1;
                    n1 * v * v + 0.75
                } else if u < 2.5 / d1 {
                    let v = u - 2.25 / d1;
                    n1 * v * v + 0.9375
                } else {
                    let v = u - 2.625 / d1;
                    n1 * v * v + 0.984375
                }
            }
            Ease::Strike => strike(u),
            Ease::Spring(zeta, cycles) => spring(u, zeta, cycles),
        }
    }
}

/// Slowly back, fast past the target, and to rest on it.
fn strike(u: f64) -> f64 {
    let part = |a: f64, b: f64| ((u - a) / (b - a)).clamp(0.0, 1.0);
    let rest = |x: f64| x * x * (3.0 - 2.0 * x);
    if u < 0.45 {
        -0.22 * rest(part(0.0, 0.45))
    } else if u < 0.62 {
        // (Fastest as it lands.)
        -0.22 + 1.3 * part(0.45, 0.62).powi(2)
    } else {
        1.08 - 0.08 * rest(part(0.62, 1.0))
    }
}

/// Step response of a damped spring over one segment, corrected so it
/// lands exactly on the target at the end.
fn spring(u: f64, zeta: f64, cycles: f64) -> f64 {
    let zeta = zeta.clamp(0.05, 2.0);
    let w = 2.0 * std::f64::consts::PI * cycles.max(0.1);
    let x = |t: f64| {
        if zeta < 1.0 {
            let wd = w * (1.0 - zeta * zeta).sqrt();
            1.0 - (-zeta * w * t).exp() * ((wd * t).cos() + zeta * w / wd * (wd * t).sin())
        } else {
            1.0 - (-w * t).exp() * (1.0 + w * t)
        }
    };
    x(u) + (1.0 - x(1.0)) * u
}

fn bezier(x: f64, x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    let coord = |t: f64, a: f64, b: f64| {
        let mt = 1.0 - t;
        3.0 * mt * mt * t * a + 3.0 * mt * t * t * b + t * t * t
    };
    // Newton iterations on x(t) = x, with bisection fallback.
    let mut t = x;
    for _ in 0..8 {
        let err = coord(t, x1, x2) - x;
        if err.abs() < 1e-7 {
            return coord(t, y1, y2);
        }
        let mt = 1.0 - t;
        let d = 3.0 * mt * mt * x1 + 6.0 * mt * t * (x2 - x1) + 3.0 * t * t * (1.0 - x2);
        if d.abs() < 1e-6 {
            break;
        }
        t -= err / d;
    }
    let (mut lo, mut hi) = (0.0, 1.0);
    t = x;
    for _ in 0..40 {
        let xv = coord(t, x1, x2);
        if (xv - x).abs() < 1e-7 {
            break;
        }
        if xv < x {
            lo = t;
        } else {
            hi = t;
        }
        t = 0.5 * (lo + hi);
    }
    coord(t, y1, y2)
}

/// How values move between keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Interp {
    /// One curve through every key: it doesn't stop at those in the middle,
    /// never overshoots, and starts and ends at rest.
    Smooth,
    /// The same, already moving at the first key and still at the last.
    Flow,
}

/// The scale on which values move between keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KeySpace {
    /// By ratio: a zoom from 1 to 2 takes as long as one from 2 to 4.
    Log,
}

/// Where `t` is among keys sorted by time.
enum Place {
    /// Before the first, after the last, or there is only one: its value.
    On(usize),
    /// Between this one and the next, this far (0..1).
    After(usize, f64),
}

fn place(keys: &[Key], t: f64) -> Option<Place> {
    let first = keys.first()?;
    if keys.len() == 1 || t <= first.t {
        return Some(Place::On(0));
    }
    if t >= keys[keys.len() - 1].t {
        return Some(Place::On(keys.len() - 1));
    }
    let i = keys.partition_point(|k| k.t <= t) - 1;
    let span = keys[i + 1].t - keys[i].t;
    Some(Place::After(i, if span > 0.0 { (t - keys[i].t) / span } else { 1.0 }))
}

/// The values of the keys either side of `t`, and how far the value has gone
/// from the one to the other (0..1, as their ease goes), for values that go
/// straight between keys: the same key twice before the first or after the
/// last.
pub(crate) fn between(keys: &[Key], t: f64) -> Option<(&[f64], &[f64], f64)> {
    Some(match place(keys, t)? {
        Place::On(i) => (&keys[i].v[..], &keys[i].v[..], 0.0),
        Place::After(i, u) => (&keys[i].v[..], &keys[i + 1].v[..], eased(&keys[i], &keys[i + 1], u)),
    })
}

/// How far the value is from key `a` to key `b`, `u` of the way in time.
fn eased(a: &Key, b: &Key, u: f64) -> f64 {
    let u = a.ease.apply(u);
    match b.ease_in {
        Ease::Linear => u,
        e => e.apply(u),
    }
}

/// Values between keys, one component at a time, as `interp` and `space` ask.
struct Between<'a> {
    keys: &'a [Key],
    /// Between this key and the next...
    i: usize,
    /// ... so far in time,
    u: f64,
    /// ... and so far along a straight way.
    eased: f64,
    interp: Option<Interp>,
    space: Option<KeySpace>,
}

impl Between<'_> {
    fn new(keys: &[Key], i: usize, u: f64, interp: Option<Interp>, space: Option<KeySpace>) -> Between<'_> {
        let eased = eased(&keys[i], &keys[i + 1], u);
        Between {
            keys,
            i,
            u,
            eased,
            interp,
            space,
        }
    }

    /// Component `k`.
    fn value(&self, k: usize) -> f64 {
        let (i, keys) = (self.i, self.keys);
        let (a, b) = (keys[i].v[k], keys[i + 1].v[k]);
        if self.interp.is_none() && self.space.is_none() {
            return a + (b - a) * self.eased;
        }
        let smooth = self.interp.is_some() && keys[i].ease != Ease::Hold;
        // The keys a smooth curve looks at: one more on each side, unless
        // the value is held there.
        let before = (smooth && i > 0 && keys[i - 1].ease != Ease::Hold).then(|| i - 1);
        let after = (smooth && i + 2 < keys.len() && keys[i + 1].ease != Ease::Hold).then_some(i + 2);
        let at = |j: usize| keys[j].v.get(k).copied().unwrap_or(b);
        // By ratio, where all it looks at have one sign.
        let seen = [before, Some(i), Some(i + 1), after];
        let log =
            self.space.is_some() && a != 0.0 && seen.iter().flatten().all(|j| at(*j) * a > 0.0 && at(*j).is_finite());
        let sign = if a < 0.0 { -1.0 } else { 1.0 };
        let there = |v: f64| if log { (v * sign).ln() } else { v };
        let back = |v: f64| if log { v.exp() * sign } else { v };
        if !smooth {
            let (x, y) = (there(a), there(b));
            return back(x + (y - x) * self.eased);
        }
        let h = keys[i + 1].t - keys[i].t;
        let d = (there(b) - there(a)) / h;
        let side = |j: usize, n: usize| {
            (
                keys[n].t - keys[j].t,
                (there(at(n)) - there(at(j))) / (keys[n].t - keys[j].t),
            )
        };
        let open = self.interp == Some(Interp::Flow);
        let m0 = match before.filter(|j| keys[i].t > keys[*j].t) {
            Some(j) => {
                let (hj, dj) = side(j, i);
                slope(hj, dj, h, d)
            }
            None if open => d,
            None => 0.0,
        };
        let m1 = match after.filter(|j| keys[*j].t > keys[i + 1].t) {
            Some(j) => {
                let (hj, dj) = side(i + 1, j);
                slope(h, d, hj, dj)
            }
            None if open => d,
            None => 0.0,
        };
        let u = self.u;
        let (u2, u3) = (u * u, u * u * u);
        back(
            (2.0 * u3 - 3.0 * u2 + 1.0) * there(a)
                + (u3 - 2.0 * u2 + u) * h * m0
                + (3.0 * u2 - 2.0 * u3) * there(b)
                + (u3 - u2) * h * m1,
        )
    }
}

/// The slope at a key between two segments (their lengths and slopes) of a
/// curve that never overshoots (Fritsch and Carlson).
fn slope(h0: f64, d0: f64, h1: f64, d1: f64) -> f64 {
    if d0 * d1 <= 0.0 {
        return 0.0;
    }
    let (w0, w1) = (2.0 * h1 + h0, h1 + 2.0 * h0);
    (w0 + w1) / (w0 / d0 + w1 / d1)
}

/// [`sample`] without allocating for up to 16 values.
pub(crate) fn sample_vals(
    keys: &[Key],
    t: f64,
    interp: Option<Interp>,
    space: Option<KeySpace>,
) -> Option<crate::Vals> {
    Some(match place(keys, t)? {
        Place::On(i) => crate::Vals::from_slice(&keys[i].v),
        Place::After(i, u) => {
            let n = keys[i].v.len().min(keys[i + 1].v.len());
            let b = Between::new(keys, i, u, interp, space);
            crate::Vals::from_fn(n, |k| b.value(k))
        }
    })
}

/// [`sample`] into `out`, as many values as fit: how many there are.
pub(crate) fn sample_to(
    keys: &[Key],
    t: f64,
    interp: Option<Interp>,
    space: Option<KeySpace>,
    out: &mut [f64],
) -> Option<usize> {
    Some(match place(keys, t)? {
        Place::On(i) => crate::vals::put(&keys[i].v, out),
        Place::After(i, u) => {
            let n = keys[i].v.len().min(keys[i + 1].v.len());
            let b = Between::new(keys, i, u, interp, space);
            for (k, v) in out.iter_mut().take(n).enumerate() {
                *v = b.value(k);
            }
            n
        }
    })
}

/// Samples a key list at `t`. Keys are assumed sorted by time.
pub(crate) fn sample(keys: &[Key], t: f64, interp: Option<Interp>, space: Option<KeySpace>) -> Option<Vec<f64>> {
    Some(match place(keys, t)? {
        Place::On(i) => keys[i].v.clone(),
        Place::After(i, u) => {
            let n = keys[i].v.len().min(keys[i + 1].v.len());
            let b = Between::new(keys, i, u, interp, space);
            (0..n).map(|k| b.value(k)).collect()
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bezier_endpoints_and_linear() {
        let e = Ease::Bezier(0.25, 0.25, 0.75, 0.75);
        assert!((e.apply(0.3) - 0.3).abs() < 1e-5);
        assert!((Ease::Bezier(0.4, 0.0, 0.2, 1.0).apply(1.0) - 1.0).abs() < 1e-6);
    }
}

#[cfg(test)]
mod ease_tests {
    use super::*;

    #[test]
    fn springs_and_backs_land_on_target_after_overshooting() {
        for e in [
            Ease::Spring(0.45, 2.0),
            Ease::Spring(0.2, 3.0),
            Ease::Spring(1.2, 1.0),
            Ease::OutBack,
            Ease::OutElastic,
            Ease::OutBounce,
        ] {
            assert!(e.apply(0.0).abs() < 1e-9, "{e:?} at 0");
            assert!((e.apply(1.0) - 1.0).abs() < 1e-9, "{e:?} at 1");
        }
        let peak = (1..100)
            .map(|i| Ease::Spring(0.45, 2.0).apply(i as f64 / 100.0))
            .fold(0.0, f64::max);
        assert!(peak > 1.05, "spring overshoots: {peak}");
        assert!(Ease::OutBack.apply(0.7) > 1.0);
    }

    #[test]
    fn eases_parse_by_name_and_with_params() {
        let k: Key = serde_json::from_str(r#"{"t": 0, "v": 1, "ease": "spring"}"#).unwrap();
        assert_eq!(k.ease, Ease::Spring(0.45, 2.0));
        let k: Key = serde_json::from_str(r#"{"t": 0, "v": 1, "ease": {"spring": [0.3, 3]}}"#).unwrap();
        assert_eq!(k.ease, Ease::Spring(0.3, 3.0));
        let k: Key = serde_json::from_str(r#"{"t": 0, "v": 1, "ease": "out_back"}"#).unwrap();
        assert_eq!(k.ease, Ease::OutBack);
        let k: Key = serde_json::from_str(r#"{"t": 0, "v": 1, "ease": {"bezier": [0.16, 1, 0.3, 1]}}"#).unwrap();
        assert_eq!(k.ease, Ease::Bezier(0.16, 1.0, 0.3, 1.0));
        assert!(serde_json::from_str::<Key>(r#"{"t": 0, "v": 1, "ease": "wobbly"}"#).is_err());
    }
}

#[cfg(test)]
mod flow_tests {
    use super::*;
    use crate::Param;

    fn param(json: &str) -> Param {
        serde_json::from_str(json).unwrap()
    }

    fn at(p: &Param, t: f64) -> f64 {
        let v = p.eval(t).unwrap();
        assert_eq!(p.eval_vals(t).unwrap().to_vec(), v);
        v[0]
    }

    fn speed(p: &Param, t: f64) -> f64 {
        (at(p, t + 1e-4) - at(p, t - 1e-4)) / 2e-4
    }

    #[test]
    fn a_smooth_curve_passes_every_key_without_stopping() {
        let p = param(r#"{"keys":[[0,0],[1,10],[3,14],[4,40]],"interp":"smooth"}"#);
        for (t, v) in [(0.0, 0.0), (1.0, 10.0), (3.0, 14.0), (4.0, 40.0)] {
            assert_eq!(at(&p, t), v);
        }
        assert!(speed(&p, 1.0) > 1.0 && speed(&p, 3.0) > 1.0);
        // At rest at both ends, one speed on both sides of a key.
        assert!(speed(&p, 2e-4).abs() < 0.1 && speed(&p, 4.0 - 2e-4).abs() < 0.1);
        assert!((speed(&p, 1.0 - 2e-4) - speed(&p, 1.0 + 2e-4)).abs() < 0.1);
        // Never past a key, and always forward.
        let mut last = 0.0;
        for i in 0..=400 {
            let v = at(&p, i as f64 / 100.0);
            assert!(v >= last - 1e-9 && v <= 40.0, "{i}");
            last = v;
        }
    }

    #[test]
    fn flow_keeps_moving_at_the_ends() {
        let p = param(r#"{"keys":[[0,0],[1,10],[2,30]],"interp":"flow"}"#);
        assert!((speed(&p, 2e-4) - 10.0).abs() < 0.1);
        assert!((speed(&p, 2.0 - 2e-4) - 20.0).abs() < 0.1);
        // Two keys are a straight line.
        let p = param(r#"{"keys":[[0,0],[2,30]],"interp":"flow"}"#);
        assert!((at(&p, 0.5) - 7.5).abs() < 1e-9);
    }

    #[test]
    fn a_turn_stops_and_a_hold_holds() {
        let p = param(r#"{"keys":[[0,0],[1,10],[2,0]],"interp":"smooth"}"#);
        assert!(speed(&p, 1.0).abs() < 0.1);
        let p = param(r#"{"keys":[[0,0],[1,10,"hold"],[2,20],[3,30]],"interp":"smooth"}"#);
        assert_eq!(at(&p, 1.9), 10.0);
        assert!(speed(&p, 2.0 + 2e-4).abs() < 0.2);
    }

    #[test]
    fn a_zoom_by_ratio_is_even() {
        let p = param(r#"{"keys":[[0,1],[4,16]],"space":"log"}"#);
        for (t, v) in [(0.0, 1.0), (1.0, 2.0), (2.0, 4.0), (3.0, 8.0), (4.0, 16.0)] {
            assert!((at(&p, t) - v).abs() < 1e-9, "{t}");
        }
        // Through zero there is no ratio: it goes straight.
        let p = param(r#"{"keys":[[0,0],[1,2]],"space":"log"}"#);
        assert_eq!(at(&p, 0.5), 1.0);
        // Flipped, each component by itself.
        let p = param(r#"{"keys":[[0,[-1,0]],[2,[-4,2]]],"space":"log"}"#);
        assert_eq!(p.eval(1.0).unwrap(), vec![-2.0, 1.0]);
        // With a smooth curve too.
        let p = param(r#"{"keys":[[0,1],[1,4],[2,16]],"space":"log","interp":"flow"}"#);
        assert!((at(&p, 0.5) - 2.0).abs() < 1e-9);
    }

    #[test]
    fn ease_in_shapes_the_arrival() {
        let p = param(r#"{"keys":[{"t":0,"v":0},{"t":1,"v":1,"ease_in":"out_cubic"}]}"#);
        assert!((at(&p, 0.5) - 0.875).abs() < 1e-9);
        let p = param(r#"{"keys":[[0,0,"in_quad"],[1,1,"linear","out_cubic"]]}"#);
        assert!((at(&p, 0.5) - (1.0 - 0.75f64.powi(3))).abs() < 1e-9);
    }

    #[test]
    fn a_strike_pulls_back_hits_and_recovers() {
        let e = Ease::Strike;
        assert_eq!(e.apply(0.0), 0.0);
        assert!((e.apply(1.0) - 1.0).abs() < 1e-9);
        assert!((e.apply(0.45) + 0.22).abs() < 1e-9);
        assert!((e.apply(0.62) - 1.08).abs() < 1e-9);
        for u in [0.45, 0.62] {
            assert!((e.apply(u - 1e-9) - e.apply(u + 1e-9)).abs() < 1e-6);
        }
    }

    #[test]
    fn new_settings_are_written_only_when_set() {
        let write = |s: &str| serde_json::to_string(&param(s)).unwrap();
        let old = r#"{"keys":[{"t":0.0,"v":[1.0],"ease":"linear"},{"t":1.0,"v":[2.0],"ease":"linear"}]}"#;
        assert_eq!(write(old), old);
        let new = r#"{"keys":[{"t":0.0,"v":[1.0],"ease":"linear"},{"t":1.0,"v":[2.0],"ease":"linear","ease_in":"strike"}],"interp":"smooth","space":"log"}"#;
        assert_eq!(write(new), new);
        assert!(serde_json::from_str::<Param>(r#"{"keys":[[0,1],[1,2]],"interp":"wobbly"}"#).is_err());
    }
}
