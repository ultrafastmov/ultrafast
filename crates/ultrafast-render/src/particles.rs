//! Deterministic particle systems: every particle's state is a closed-form
//! function of (seed, index, time), so any frame renders in any order and
//! scrubbing or editing never needs a simulation history. Each particle keeps
//! the place and throw its emitter had when it was born.

use crate::RenderError;
use crate::ops::{parse_hex, srgb_to_linear, text};
use ultrafast_graph::{Node, Param};

/// GPU layout per particle (12 floats); see shaders/particles.slang.
pub const STRIDE: usize = 12;

pub struct Particles {
    pub data: Vec<f32>,
    pub count: usize,
    /// Frame-space bounds of everything drawn.
    pub bounds: [f64; 4],
}

pub(crate) fn hash(seed: u32, i: u32, k: u32) -> f64 {
    // PCG-style integer hash to [0, 1).
    let mut x = seed.wrapping_mul(0x9E37_79B9) ^ i.wrapping_mul(0x85EB_CA6B) ^ k.wrapping_mul(0xC2B2_AE35);
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x as f64 / 4_294_967_296.0
}

/// How often a rate that changes is read, s.
const STEP: f64 = 1.0 / 240.0;
/// Multiples of it less their whole parts are spread evenly.
const GOLDEN: f64 = 0.618_033_988_749_895;

#[derive(Clone, Copy)]
struct R<'a> {
    node: &'a Node,
    t: f64,
}

impl R<'_> {
    fn v(&self, name: &str, d: &[f64]) -> Vec<f64> {
        let mut v = self
            .node
            .params
            .get(name)
            .and_then(|p| p.eval(self.t))
            .unwrap_or_else(|| d.to_vec());
        if v.len() == 1 && d.len() > 1 {
            v = vec![v[0]; d.len()];
        }
        v.resize(d.len(), 0.0);
        v
    }
    fn n(&self, name: &str, d: f64) -> f64 {
        self.v(name, &[d])[0]
    }
    fn color(&self, name: &str, d: [f64; 4]) -> [f64; 4] {
        match self.node.params.get(name) {
            Some(Param::Text(s)) => parse_hex(s).unwrap_or(d),
            Some(p) => match p.eval(self.t) {
                Some(v) if v.len() == 4 => [v[0], v[1], v[2], v[3]],
                Some(v) if v.len() == 3 => [v[0], v[1], v[2], 1.0],
                _ => d,
            },
            None => d,
        }
    }
}

/// Where particles are born (and copies stand): a rectangle, or along or
/// inside a drawn shape.
pub(crate) enum Emitter {
    Area,
    /// Points along a line, evenly by length (from the emitter's position).
    Line(Vec<([f64; 2], f64)>),
    /// Triangles that fill a shape, each with the area up to its end.
    Inside(Vec<([[f64; 2]; 3], f64)>),
}

impl Emitter {
    fn of(node: &Node) -> Result<Emitter, String> {
        let Some(d) = text(node, "emitter").filter(|d| !d.trim().is_empty()) else {
            return Ok(Emitter::Area);
        };
        match node.params.get("emitter_fill") {
            Some(Param::Bool(true)) => Emitter::inside(d),
            _ => Emitter::line(d),
        }
    }

    /// Inside the shape `d` (SVG path data).
    pub fn inside(d: &str) -> Result<Emitter, String> {
        let lines = crate::geom::outline(d).map_err(|e| format!("invalid SVG path data: {e}"))?;
        let mut all = Vec::new();
        let mut area = 0.0;
        for t in triangles(&lines) {
            let [a, b, c] = t;
            area += ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])).abs() / 2.0;
            all.push((t, area));
        }
        match area > 0.0 {
            true => Ok(Emitter::Inside(all)),
            false => Err("a shape with an inside is needed".into()),
        }
    }

    /// Along the line `d` (SVG path data).
    pub fn line(d: &str) -> Result<Emitter, String> {
        let lines = crate::geom::outline(d).map_err(|e| format!("invalid SVG path data: {e}"))?;
        let mut all: Vec<([f64; 2], f64)> = Vec::new();
        let mut length = 0.0;
        for line in lines {
            for (k, p) in line.iter().enumerate() {
                // (Between lines nothing is born: no length is added.)
                if k > 0 {
                    let q = line[k - 1];
                    length += (p[0] - q[0]).hypot(p[1] - q[1]);
                }
                all.push((*p, length));
            }
        }
        match length > 0.0 {
            true => Ok(Emitter::Line(all)),
            false => Err("the line has no length".into()),
        }
    }

    /// How long its line is.
    pub fn length(&self) -> f64 {
        match self {
            Emitter::Line(all) => all.last().map_or(0.0, |l| l.1),
            _ => 0.0,
        }
    }

    /// The point `s` px along its line, and the way it goes there.
    pub fn along(&self, s: f64) -> ([f64; 2], [f64; 2]) {
        let Emitter::Line(all) = self else {
            return ([0.0; 2], [1.0, 0.0]);
        };
        let k = all.partition_point(|p| p.1 <= s).clamp(1, all.len() - 1);
        let ((a, la), (b, lb)) = (all[k - 1], all[k]);
        let len = (lb - la).max(1e-9);
        let f = ((s - la) / len).clamp(0.0, 1.0);
        let d = [b[0] - a[0], b[1] - a[1]];
        ([a[0] + d[0] * f, a[1] + d[1] * f], [d[0] / len, d[1] / len])
    }

    /// A birthplace: `u` picks where along (or which part), `v` and `w` where
    /// in it, all 0..1.
    pub fn place(&self, u: f64, v: f64, w: f64) -> [f64; 2] {
        match self {
            Emitter::Area => [0.0; 2],
            Emitter::Line(all) => {
                let at = u * all.last().map_or(0.0, |l| l.1);
                let k = all.partition_point(|p| p.1 < at).clamp(1, all.len() - 1);
                let ((a, la), (b, lb)) = (all[k - 1], all[k]);
                let f = if lb > la {
                    ((at - la) / (lb - la)).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]
            }
            Emitter::Inside(all) => {
                let at = u * all.last().map_or(0.0, |l| l.1);
                let k = all.partition_point(|p| p.1 < at).min(all.len() - 1);
                let [a, b, c] = all[k].0;
                let (mut v, mut w) = (v, w);
                if v + w > 1.0 {
                    (v, w) = (1.0 - v, 1.0 - w);
                }
                let of = |i: usize| a[i] + (b[i] - a[i]) * v + (c[i] - a[i]) * w;
                [of(0), of(1)]
            }
        }
    }
}

/// Triangles that fill closed lines.
fn triangles(lines: &[Vec<[f64; 2]>]) -> Vec<[[f64; 2]; 3]> {
    use lyon_tessellation::geometry_builder::{BuffersBuilder, VertexBuffers};
    use lyon_tessellation::{FillOptions, FillTessellator, FillVertex, math, path::Path};
    let mut path = Path::builder();
    for line in lines {
        let of = |p: [f64; 2]| math::point(p[0] as f32, p[1] as f32);
        path.begin(of(line[0]));
        line[1..].iter().for_each(|p| {
            path.line_to(of(*p));
        });
        path.end(true);
    }
    let mut out: VertexBuffers<[f64; 2], u32> = VertexBuffers::new();
    let done = FillTessellator::new().tessellate_path(
        &path.build(),
        &FillOptions::non_zero(),
        &mut BuffersBuilder::new(&mut out, |v: FillVertex| {
            let p = v.position();
            [p.x as f64, p.y as f64]
        }),
    );
    if done.is_err() {
        return Vec::new();
    }
    let at = |i: u32| out.vertices[i as usize];
    out.indices
        .chunks_exact(3)
        .map(|t| [at(t[0]), at(t[1]), at(t[2])])
        .collect()
}

/// How a particle flies: where it starts, how fast, and what bends its way.
#[derive(Clone, Copy)]
struct Flight {
    p: [f64; 2],
    v: [f64; 2],
    gravity: [f64; 2],
    drag: f64,
}

impl Flight {
    /// Its place and velocity after `age` seconds. Linear drag has an exact
    /// closed form; without drag it is ballistic.
    fn at(&self, age: f64) -> ([f64; 2], [f64; 2]) {
        let one = |k: usize| {
            let (p, v, g) = (self.p[k], self.v[k], self.gravity[k]);
            if self.drag > 1e-6 {
                let e = (-self.drag * age).exp();
                let f = (1.0 - e) / self.drag;
                (p + v * f + g * (age - f) / self.drag, v * e + g * f)
            } else {
                (p + v * age + 0.5 * g * age * age, v + g * age)
            }
        };
        let (x, y) = (one(0), one(1));
        ([x.0, y.0], [x.1, y.1])
    }

    /// When, up to `most`, it comes down onto the line at `y`.
    fn lands(&self, y: f64, most: f64) -> Option<f64> {
        let above = |t: f64| y - self.at(t).0[1];
        // It starts above the line (or leaves it upward): the first time it
        // is below is between two of these.
        let steps = 48;
        let mut last = 0.0;
        for i in 1..=steps {
            let t = most * i as f64 / steps as f64;
            if above(t) < 0.0 {
                if above(last) < 0.0 {
                    return (last == 0.0).then_some(0.0);
                }
                let (mut a, mut b) = (last, t);
                for _ in 0..30 {
                    let m = (a + b) / 2.0;
                    if above(m) < 0.0 { b = m } else { a = m }
                }
                return Some(a);
            }
            last = t;
        }
        None
    }
}

/// What happens where particles meet the ground.
#[derive(Clone, Copy, PartialEq)]
enum Landing {
    Stop,
    Bounce,
    Vanish,
    Splash,
}

/// Droplets a splash throws up, and how long they live (s).
const DROPLETS: u32 = 4;
const DROPLET_LIFE: f64 = 0.28;
/// Bounces followed before a particle lies still.
const BOUNCES: usize = 6;

/// A particle's way, with the ground in it: where it is at `age`, and how
/// long since it hit for good (a splash).
fn landed(f: Flight, age: f64, life: f64, ground: f64, how: Landing, bounce: f64) -> ([f64; 2], [f64; 2], Option<f64>) {
    let mut f = f;
    let mut from = 0.0;
    for _ in 0..=BOUNCES {
        let Some(hit) = f.lands(ground, life - from) else { break };
        let at = from + hit;
        if age <= at {
            break;
        }
        let (p, v) = f.at(hit);
        match how {
            Landing::Stop => return ([p[0], ground], [0.0; 2], None),
            Landing::Vanish | Landing::Splash => return ([p[0], ground], v, Some(age - at)),
            Landing::Bounce => {
                let up = -v[1].abs() * bounce;
                if up.abs() < 8.0 {
                    return ([p[0], ground], [0.0; 2], None);
                }
                f.p = [p[0], ground];
                f.v = [v[0] * (0.5 + 0.5 * bounce), up];
                from = at;
            }
        }
    }
    let (p, v) = f.at(age - from);
    let p = [p[0], if from > 0.0 { p[1].min(ground) } else { p[1] }];
    (p, v, None)
}

/// Evaluates every particle alive at local time `t`.
pub fn evaluate(id: &str, node: &Node, t: f64) -> Result<Particles, RenderError> {
    let r = R { node, t };
    let bad = |param: &str, reason: String| RenderError::BadParam {
        node: id.into(),
        param: param.into(),
        reason,
    };
    let seed = r.n("seed", 1.0) as u32;
    let rate = r.n("rate", 60.0).max(0.0);
    let max = r.n("max", 5000.0).clamp(0.0, 200_000.0) as usize;
    let life = r.v("life", &[1.5, 2.5]);
    let gravity = r.v("gravity", &[0.0, 300.0]);
    let drag = r.n("drag", 0.0).max(0.0);
    let size = r.v("size", &[8.0, 2.0]);
    let jitter = r.n("size_jitter", 0.3).clamp(0.0, 1.0);
    let spin = r.v("spin", &[0.0, 0.0]);
    let turned = r.v("rotation", &[0.0, 360.0]);
    let c0 = r.color("color_start", [1.0, 1.0, 1.0, 1.0]);
    let c1 = r.color("color_end", c0);
    let fade_in = r.n("fade_in", 0.1).max(1e-6);
    let fade_out = r.n("fade_out", 0.3).max(1e-6);
    let emit_start = r.n("emit_start", 0.0);
    let emit_end = r.n("emit_end", f64::INFINITY);
    let stretch = r.n("stretch", 0.0).max(0.0);
    // How wide and high one is for its size.
    let carried = crate::instances::carried(node).map(|c| c.1);
    let [wide, high] = carried.unwrap_or([1.0; 2]);
    let shape = match text(node, "shape").unwrap_or("circle") {
        "circle" => 0.0,
        "square" => 1.0,
        "spark" => 2.0,
        "sprite" if carried.is_some() => 4.0,
        "sprite" => 3.0,
        o => {
            return Err(bad(
                "shape",
                format!("unknown shape `{o}` (circle | square | spark | sprite)"),
            ));
        }
    };
    let emitter = Emitter::of(node).map_err(|why| bad("emitter", why))?;
    let ground = node
        .params
        .get("ground")
        .and_then(|p| p.eval(t))
        .and_then(|v| v.first().copied());
    let how = match text(node, "landing").unwrap_or("stop") {
        "stop" => Landing::Stop,
        "bounce" => Landing::Bounce,
        "vanish" => Landing::Vanish,
        "splash" => Landing::Splash,
        o => {
            return Err(bad(
                "landing",
                format!("unknown landing `{o}` (stop | bounce | vanish | splash)"),
            ));
        }
    };
    let bounce = r.n("bounce", 0.45).clamp(0.0, 1.0);
    // A particle keeps what its emitter was when it was born: where, how big
    // and which way it threw.
    let born = |t: f64| {
        let r = R { node, t };
        (
            r.v("position", &[960.0, 540.0]),
            r.v("emitter_size", &[0.0, 0.0]),
            r.n("direction", -90.0).to_radians(),
            r.n("spread", 30.0).to_radians(),
            r.v("speed", &[200.0, 400.0]),
        )
    };
    let moving = ["position", "emitter_size", "direction", "spread", "speed"]
        .iter()
        .any(|k| node.params.get(*k).is_some_and(Param::is_animated));
    let still = born(t);
    let max_life = life[0].max(life[1]);
    // What is thrown up lives on after what hit the ground.
    let splash = how == Landing::Splash && ground.is_some();
    let after = if splash { DROPLET_LIFE } else { 0.0 };
    let mut out = Particles {
        data: Vec::new(),
        count: 0,
        bounds: [f64::MAX, f64::MAX, f64::MIN, f64::MIN],
    };
    let none = Particles {
        data: Vec::new(),
        count: 0,
        bounds: [0.0; 4],
    };
    // Births since the oldest that may be alive: which, and when.
    let changes = node.params.get("rate").is_some_and(Param::is_animated);
    let per_s = if changes { 1.0 / STEP } else { rate };
    if per_s <= 0.0 {
        return Ok(none);
    }
    let first = (((t - max_life - after - emit_start) * per_s).floor().max(0.0)) as u64;
    let last = ((t.min(emit_end) - emit_start) * per_s).floor();
    if last < 0.0 {
        return Ok(none);
    }
    let last = last as u64;
    let when = move |n: u64, ii: u32| (ii, emit_start + (n as f64 + hash(seed, ii, 0)) / per_s);
    let births: Box<dyn Iterator<Item = (u32, f64)>> = match changes {
        false => Box::new((first..=last).map(move |i| when(i, i as u32))),
        // As many a step as the rate says then, whatever it says later.
        true => Box::new((first..=last).flat_map(move |k| {
            let t = emit_start + (k as f64 + 0.5) * STEP;
            let due = R { node, t }.n("rate", 60.0).max(0.0) * STEP;
            // (Parts of one come evenly.)
            let part = (hash(seed, 0, 12) + k as f64 * GOLDEN).fract();
            let n = (due + part).floor().min(max as f64) as u32;
            (0..n).map(move |j| when(k, (k as u32).wrapping_mul(8191).wrapping_add(j)))
        })),
    };
    let mut add = |p: [f64; 2], v: [f64; 2], s: f64, rot: f64, col: [f64; 4]| {
        let half = (s / 2.0 * high).max(0.05);
        let alpha = col[3].clamp(0.0, 1.0);
        let lin = |x: f64| srgb_to_linear(x.clamp(0.0, 1.0)) * alpha;
        let st = (1.0 + stretch * v[0].hypot(v[1]) / 400.0) * wide / high - 1.0;
        out.data.extend([
            p[0] as f32,
            p[1] as f32,
            half as f32,
            rot as f32,
            lin(col[0]) as f32,
            lin(col[1]) as f32,
            lin(col[2]) as f32,
            alpha as f32,
            v[0] as f32,
            v[1] as f32,
            st as f32,
            shape,
        ]);
        // (One with corners reaches farther as it turns.)
        let corners = if shape == 1.0 || shape > 2.5 { half } else { 0.0 };
        let reach = (half * (1.0 + st).max(1.0)).hypot(corners) + 2.0;
        let b = &mut out.bounds;
        *b = [
            b[0].min(p[0] - reach),
            b[1].min(p[1] - reach),
            b[2].max(p[0] + reach),
            b[3].max(p[1] + reach),
        ];
        out.count += 1;
        out.count
    };
    let mut count = 0;
    for (ii, spawn) in births {
        if count >= max {
            break;
        }
        let h = |k: u32| hash(seed, ii, k);
        let lifetime = life[0] + (life[1] - life[0]) * h(1);
        let age = t - spawn;
        if age < 0.0 || age >= lifetime + after || spawn > emit_end {
            continue;
        }
        let here;
        let (pos, area, dir, spread, speed) = match moving {
            true => {
                here = born(spawn);
                &here
            }
            false => &still,
        };
        let a = dir + (h(2) - 0.5) * spread;
        let sp = speed[0] + (speed[1] - speed[0]) * h(3);
        let from = emitter.place(h(9), h(10), h(11));
        let flight = Flight {
            p: [
                pos[0] + from[0] + (h(4) - 0.5) * area[0],
                pos[1] + from[1] + (h(5) - 0.5) * area[1],
            ],
            v: [a.cos() * sp, a.sin() * sp],
            gravity: [gravity[0], gravity[1]],
            drag,
        };
        let (p, v, hit) = match ground {
            Some(y) => landed(flight, age.min(lifetime), lifetime, y, how, bounce),
            None => {
                let (p, v) = flight.at(age.min(lifetime));
                (p, v, None)
            }
        };
        let full = |u: f64| (size[0] + (size[1] - size[0]) * u) * (1.0 - jitter * h(6));
        let color = |u: f64, fade: f64| -> [f64; 4] {
            let mut c: [f64; 4] = std::array::from_fn(|k| c0[k] + (c1[k] - c0[k]) * u);
            c[3] = (c[3] * fade).clamp(0.0, 1.0);
            c
        };
        if let Some(since) = hit {
            // (Its time on the ground is counted on, past its life too.)
            let since = since + (age - lifetime).max(0.0);
            if how == Landing::Splash && since < DROPLET_LIFE {
                let u = since / DROPLET_LIFE;
                for d in 0..DROPLETS {
                    let g = |k: u32| hash(seed ^ 0x51ab, ii.wrapping_mul(DROPLETS).wrapping_add(d), k);
                    let a = (-90.0 + (g(0) - 0.5) * 120.0).to_radians();
                    let s = v[1].abs().clamp(60.0, 900.0) * (0.12 + 0.2 * g(1));
                    let f = Flight {
                        p,
                        v: [a.cos() * s + v[0] * 0.1, a.sin() * s],
                        gravity: [0.0, 900.0],
                        drag: 0.0,
                    };
                    let (q, w) = f.at(since);
                    count = add(q, w, full(1.0) * (0.35 + 0.35 * g(2)), 0.0, color(1.0, 1.0 - u * u));
                }
            }
            continue;
        }
        if age >= lifetime {
            continue;
        }
        let u = age / lifetime;
        let rot =
            (turned[0] + (turned[1] - turned[0]) * h(7) + (spin[0] + (spin[1] - spin[0]) * h(8)) * age).to_radians();
        let fade = (u / fade_in).min(1.0) * ((1.0 - u) / fade_out).min(1.0);
        count = add(p, v, full(u), rot, color(u, fade));
    }
    if out.count == 0 {
        out.bounds = [0.0; 4];
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_bounded() {
        let node: Node = serde_json::from_str(r#"{"op":"particles","params":{"rate":100,"life":[1,1]}}"#).unwrap();
        let a = evaluate("p", &node, 2.0).unwrap();
        let b = evaluate("p", &node, 2.0).unwrap();
        assert_eq!(a.data, b.data);
        // About one second of particles alive at 100/s.
        assert!((90..=110).contains(&a.count), "{}", a.count);
    }

    fn node(params: &str) -> Node {
        serde_json::from_str(&format!(r#"{{"op":"particles","params":{{{params}}}}}"#)).unwrap()
    }

    /// (x, y) of every particle.
    fn places(n: &Node, t: f64) -> Vec<[f32; 2]> {
        let p = evaluate("p", n, t).unwrap();
        p.data.chunks_exact(STRIDE).map(|d| [d[0], d[1]]).collect()
    }

    #[test]
    fn a_moving_emitter_leaves_its_particles_behind() {
        let n =
            node(r#""position":{"keys":[[0,[0,0]],[2,[200,0]]]},"rate":50,"life":[1,1],"speed":[0,0],"gravity":[0,0]"#);
        let at = places(&n, 1.5);
        let xs: Vec<f32> = at.iter().map(|p| p[0]).collect();
        let (lo, hi) = (
            xs.iter().copied().fold(f32::MAX, f32::min),
            xs.iter().copied().fold(0.0, f32::max),
        );
        // Born over the last second: from where the emitter was, to where it is.
        assert!((50.0..56.0).contains(&lo) && (144.0..=150.0).contains(&hi), "{lo} {hi}");
    }

    /// A burst flies on after it: what the rate is now says nothing of what
    /// was thrown before.
    #[test]
    fn a_rate_that_changes_leaves_what_was_thrown_alone() {
        let rest = r#""emitter_size":[1000,1000],"life":[1,1],"speed":[0,0],"gravity":[0,0]"#;
        let burst = node(&format!(
            r#""rate":{{"keys":[[0,0,"hold"],[1,400,"hold"],[1.1,0]]}},{rest}"#
        ));
        let count = |t: f64| places(&burst, t).len();
        assert_eq!(count(0.9), 0);
        assert!((18..=22).contains(&count(1.05)), "{}", count(1.05));
        assert!((39..=41).contains(&count(1.5)), "{}", count(1.5));
        assert_eq!(count(2.2), 0);
        // All the while each stays where it was born, whether fewer follow or
        // more, and however the rate is said.
        for rate in [
            r#"{"keys":[[0,40],[2,400],[4,10]]}"#,
            r#"{"keys":[[0,0,"hold"],[0.3,300,"hold"],[0.4,0,"hold"],[0.5,0]],"repeat":"cycle"}"#,
            r#"{"expr":"100 + 90 * sin(t * 5)"}"#,
        ] {
            let n = node(&format!(r#""rate":{rate},{rest}"#));
            for k in 60..200 {
                let t = k as f64 / 60.0;
                let (now, next) = (places(&n, t), places(&n, t + 1.0 / 60.0));
                // (Those older than a life by then are gone.)
                let left = now.iter().filter(|p| !next.contains(p)).count();
                assert!(left <= 9, "{rate} at {t}: {left} of {} are elsewhere", now.len());
            }
        }
        // As many as it says, evenly: a steady one by any other name.
        let steady = node(&format!(r#""rate":{{"expr":"100 + 0 * t"}},{rest}"#));
        for k in 0..50 {
            let n = places(&steady, 2.0 + k as f64 * 0.037).len();
            assert!((98..=102).contains(&n), "{n}");
        }
    }

    #[test]
    fn emitters_along_a_line_and_inside_a_shape() {
        let n = node(
            r#""emitter":"M0 0 H100 V50","position":[10,20],"rate":400,"life":[1,1],"speed":[0,0],"gravity":[0,0]"#,
        );
        let at = places(&n, 1.0);
        assert!(
            at.iter()
                .all(|[x, y]| (*y - 20.0).abs() < 1e-3 || (*x - 110.0).abs() < 1e-3)
        );
        // Evenly by length: two thirds of it is the first side.
        let first = at.iter().filter(|p| (p[1] - 20.0).abs() < 1e-3).count() as f64 / at.len() as f64;
        assert!((first - 2.0 / 3.0).abs() < 0.06, "{first}");
        let n = node(
            r#""emitter":"M0 0 L100 0 L0 100 Z","emitter_fill":true,"position":[0,0],"rate":600,"life":[1,1],"speed":[0,0],"gravity":[0,0]"#,
        );
        let at = places(&n, 1.0);
        assert!(at.iter().all(|[x, y]| *x >= -0.01 && *y >= -0.01 && x + y <= 100.01));
        assert!(at.iter().any(|p| p[0] > 70.0) && at.iter().any(|p| p[1] > 70.0));
        assert!(evaluate("p", &node(r#""emitter":"M0 0""#), 1.0).is_err());
    }

    #[test]
    fn particles_land_bounce_and_splash() {
        let of = |landing: &str| {
            node(&format!(
                r#""position":[0,0],"rate":80,"life":[2,2],"speed":[0,0],"gravity":[0,800],"ground":100,"landing":"{landing}""#
            ))
        };
        // Half a second to the ground: what is older lies on it.
        let stopped = places(&of("stop"), 2.0);
        assert!(stopped.iter().filter(|p| p[1] == 100.0).count() > 100);
        assert!(stopped.iter().all(|p| p[1] <= 100.0));
        let gone = places(&of("vanish"), 2.0);
        assert!(gone.len() < 50 && gone.iter().all(|p| p[1] < 100.0), "{}", gone.len());
        let splash = places(&of("splash"), 2.0);
        assert!(splash.len() > gone.len() + 40, "{} {}", splash.len(), gone.len());
        let bounced = places(&of("bounce"), 2.0);
        assert!(bounced.iter().all(|p| p[1] <= 100.0 + 1e-3));
        let at = |age: f64| {
            let f = Flight {
                p: [0.0; 2],
                v: [0.0; 2],
                gravity: [0.0, 800.0],
                drag: 0.0,
            };
            landed(f, age, 2.0, 100.0, Landing::Bounce, 0.5)
        };
        assert!((at(0.4).0[1] - 64.0).abs() < 1e-6);
        // It leaves the ground at half the 400 px/s it came with.
        let (p, v, _) = at(0.6);
        assert!((v[1] + 120.0).abs() < 1.0 && (p[1] - 84.0).abs() < 0.5, "{p:?} {v:?}");
    }
}
