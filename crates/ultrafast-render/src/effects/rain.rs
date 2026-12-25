//! Rain: `rain`, `ripples`, `splashes`, `drip_curtain`, `lightning`.

use super::*;

pub(super) const SHADED: &[Shaded] = &[
    Shaded {
        op: "rain",
        code: include_str!("../../shaders/effects/rain.slang"),
        args: &[
            Arg::Num("angle", 12.0),
            Arg::Num("speed", 1450.0),
            Arg::Num("density", 0.5),
            Arg::Num("length", 78.0),
            Arg::Num("thickness", 2.1),
            Arg::Alpha("opacity", 0.42, "color"),
            Arg::Rgb("color", "#c9e3f0"),
            Arg::Num("spacing", 22.0),
            Arg::Num("seed", 0.0),
        ],
        within: anywhere,
    },
    Shaded {
        op: "ripples",
        code: include_str!("../../shaders/effects/ripples.slang"),
        args: &[
            Arg::Num("spacing", 60.0),
            Arg::Num("squash", 0.3),
            Arg::Num("radius", 26.0),
            Arg::Num("rate", 1.2),
            Arg::Num("thickness", 2.0),
            Arg::Rgb("color", "#d8eef6"),
            Arg::Alpha("opacity", 0.55, "color"),
            Arg::Num("seed", 0.0),
        ],
        within: anywhere,
    },
];

pub(super) const MADE: &[Made] = &[
    Made {
        op: "splashes",
        make: splashes,
    },
    Made {
        op: "drip_curtain",
        make: drip_curtain,
    },
    Made {
        op: "lightning",
        make: lightning,
    },
];

fn v(a: f64, b: f64) -> Param {
    Param::Vector(vec![a, b])
}

/// Droplets that jump off a line.
fn splashes(id: &str, n: &Node, fmt: &Format) -> Result<Nodes, String> {
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let a = point(n, "start", [0.0, 0.8 * h]);
    let b = point(n, "end", [w, 0.8 * h]);
    let (tall, size) = (num(n, "height", 1.0), num(n, "size", 3.2));
    let p = particles(
        n,
        vec![
            ("emitter", Param::Text(format!("M{} {} L{} {}", a[0], a[1], b[0], b[1]))),
            ("position", v(0.0, 0.0)),
            ("emitter_size", v(0.0, num(n, "depth", 6.0))),
            ("rate", or(n, "rate", Param::Number(260.0))),
            ("seed", or(n, "seed", Param::Number(1.0))),
            ("color_start", or(n, "color", Param::Text("#d6ecf5".into()))),
            ("life", v(0.16 * tall.max(0.2).sqrt(), 0.34 * tall.max(0.2).sqrt())),
            ("direction", Param::Number(-90.0)),
            ("spread", Param::Number(70.0)),
            ("speed", v(70.0 * tall, 190.0 * tall)),
            ("gravity", v(0.0, 1100.0)),
            ("size", v(size, size * 0.4)),
            ("size_jitter", Param::Number(0.5)),
            ("fade_in", Param::Number(0.0)),
            ("fade_out", Param::Number(0.5)),
            ("emit_start", Param::Number(-1.0)),
        ],
    );
    Ok(one(id, p))
}

/// Water pouring off an edge.
fn drip_curtain(id: &str, n: &Node, fmt: &Format) -> Result<Nodes, String> {
    let Some(d) = ops::text(n, "d").filter(|d| !d.trim().is_empty()) else {
        return Err("`drip_curtain` needs `d`: the edge the water leaves, as SVG path data".into());
    };
    let lines = crate::geom::outline(d).map_err(|e| format!("`d`: invalid SVG path data: {e}"))?;
    let length: f64 = lines
        .iter()
        .flat_map(|l| l.windows(2))
        .map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]))
        .sum();
    let top = lines.iter().flatten().map(|p| p[1]).fold(f64::MAX, f64::min);
    let ground = num(n, "ground", 0.8 * fmt.height as f64);
    let (slow, fast, pull) = (420.0, 620.0, 1500.0);
    // Long enough to fall all the way, from the highest of it.
    let fall = (ground - top).max(40.0);
    let life = (-slow + (slow * slow + 2.0 * pull * fall).sqrt()) / pull + 0.05;
    let size = num(n, "size", 4.2);
    let per_px = num(n, "rate", 1.6);
    let rate = (per_px * length).clamp(1.0, 20_000.0);
    let p = particles(
        n,
        vec![
            ("emitter", Param::Text(d.to_string())),
            ("position", v(0.0, 0.0)),
            ("emitter_size", v(0.0, 3.0)),
            ("rate", Param::Number(rate)),
            ("max", Param::Number(40_000.0)),
            ("seed", or(n, "seed", Param::Number(3.0))),
            ("color_start", or(n, "color", Param::Text("#cfe6f2".into()))),
            ("life", v(life, life)),
            ("direction", Param::Number(90.0)),
            ("spread", Param::Number(3.0)),
            ("speed", v(slow, fast)),
            ("gravity", v(0.0, pull)),
            ("size", v(size, size * 0.8)),
            ("size_jitter", Param::Number(0.4)),
            ("fade_in", Param::Number(0.02)),
            ("fade_out", Param::Number(0.1)),
            ("shape", Param::Text("spark".into())),
            ("stretch", Param::Number(0.05)),
            ("ground", Param::Number(ground)),
            ("landing", Param::Text("splash".into())),
            ("emit_start", Param::Number(-life - 0.5)),
        ],
    );
    Ok(one(id, p))
}

/// Random numbers one after another, 0..1.
struct Rolls(u32, u32);

impl Rolls {
    fn next(&mut self) -> f64 {
        self.1 += 1;
        crate::particles::hash(self.0, self.1, 7)
    }

    fn around(&mut self, most: f64) -> f64 {
        (self.next() - 0.5) * 2.0 * most
    }
}

/// A jagged line and those that fork off it, each with how thick it is.
fn bolt(a: [f64; 2], b: [f64; 2], thick: f64, forks: usize, r: &mut Rolls, out: &mut Vec<(Vec<[f64; 2]>, f64)>) {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len = dx.hypot(dy).max(1.0);
    let n = ((len / 45.0).round() as usize).clamp(5, 24);
    let (nx, ny) = (-dy / len, dx / len);
    let mut line = vec![a];
    for i in 1..n {
        let f = i as f64 / n as f64;
        let off = r.around(len * 0.085) * (f * (1.0 - f) * 4.0).sqrt();
        line.push([a[0] + dx * f + nx * off, a[1] + dy * f + ny * off]);
    }
    line.push(b);
    for _ in 0..forks {
        let at = line[1 + (r.next() * (n - 2) as f64) as usize];
        let side = if r.next() < 0.5 { -1.0 } else { 1.0 };
        let turn = dy.atan2(dx) + side * (0.4 + 0.5 * r.next());
        let far = len * (0.2 + 0.2 * r.next());
        let to = [at[0] + turn.cos() * far, at[1] + turn.sin() * far];
        bolt(at, to, thick * 0.5, forks / 2, r, out);
    }
    out.push((line, thick));
}

/// A bolt as a filled outline: each line a ribbon that thins to its end.
fn outline(lines: &[(Vec<[f64; 2]>, f64)], grow: f64) -> String {
    let mut d = String::new();
    for (line, thick) in lines {
        let last = (line.len() - 1) as f64;
        let side = |sign: f64| -> Vec<[f64; 2]> {
            (0..line.len())
                .map(|i| {
                    let p = line[i];
                    let (q, r) = (line[i.saturating_sub(1)], line[(i + 1).min(line.len() - 1)]);
                    let (dx, dy) = (r[0] - q[0], r[1] - q[1]);
                    let l = dx.hypot(dy).max(1e-6);
                    let w = (thick * (1.0 - 0.75 * i as f64 / last) + grow) / 2.0 * sign;
                    [p[0] - dy / l * w, p[1] + dx / l * w]
                })
                .collect()
        };
        let mut ring = side(1.0);
        ring.extend(side(-1.0).into_iter().rev());
        for (i, p) in ring.iter().enumerate() {
            d += &format!("{}{:.1} {:.1}", if i == 0 { "M" } else { "L" }, p[0], p[1]);
        }
        d += "Z";
    }
    d
}

/// Bolts at given times, each a strike and a weaker flicker after it, with a
/// glow and a flash of the whole frame.
fn lightning(id: &str, n: &Node, fmt: &Format) -> Result<Nodes, String> {
    let (w, h) = (fmt.width as f64, fmt.height as f64);
    let a = point(n, "start", [0.55 * w, 0.0]);
    let b = point(n, "end", [0.5 * w, 0.7 * h]);
    let at = match n.params.get("at").and_then(|p| p.eval(0.0)) {
        Some(v) if !v.is_empty() => v,
        _ => vec![0.0],
    };
    let (thick, flash) = (num(n, "thickness", 8.0), num(n, "flash", 0.35));
    let forks = num(n, "forks", 4.0).clamp(0.0, 12.0) as usize;
    let seed = num(n, "seed", 1.0) as u32;
    let color = Color::of(n, "color", "#f4f7ff");
    let glow = Color::of(n, "glow_color", "#9fb6ff");
    let beat = |t0: f64, width: f64| {
        format!(
            "exp(-((t - {t0:.4}) / {width:.4}) ^ 2) + 0.6 * exp(-((t - {:.4}) / {:.4}) ^ 2)",
            t0 + 0.16,
            width * 0.8
        )
    };
    let expr = |s: String| -> Result<Param, String> {
        serde_json::from_value(serde_json::json!({ "expr": s })).map_err(|e| e.to_string())
    };
    let mut out = Nodes::new();
    let mut layers: Vec<NodeId> = Vec::new();
    let with = |mut x: Node| {
        x.timing = n.timing;
        x
    };
    if flash > 0.0 {
        let sum: Vec<String> = at.iter().map(|t| beat(*t, 0.06)).collect();
        let white = node("solid", [("color", Param::Text(glow.hex(None)))], []);
        let lit = node(
            "opacity",
            [("opacity", expr(format!("min(1, {flash:.3} * ({}))", sum.join(" + ")))?)],
            [("source", format!("{id}/white"))],
        );
        out.insert(format!("{id}/white"), with(white));
        let mut lit = lit;
        lit.timing = clock(n);
        out.insert(format!("{id}/flash"), lit);
        layers.push(format!("{id}/flash"));
    }
    for (k, t0) in at.iter().enumerate() {
        let mut lines = Vec::new();
        bolt(
            a,
            b,
            thick,
            forks,
            &mut Rolls(seed.wrapping_add(k as u32 * 7919), 0),
            &mut lines,
        );
        let shown = beat(*t0, 0.045);
        let path = |d: String, c: String, op: String| -> Result<Node, String> {
            Ok(with(node(
                "path",
                [
                    ("d", Param::Text(d)),
                    ("color", Param::Text(c)),
                    ("opacity", expr(op)?),
                    ("toon", Param::Bool(false)),
                ],
                [],
            )))
        };
        let (halo, soft, core) = (
            format!("{id}/halo{k}"),
            format!("{id}/soft{k}"),
            format!("{id}/bolt{k}"),
        );
        out.insert(
            halo.clone(),
            path(outline(&lines, thick * 2.4), glow.hex(None), format!("0.4 * ({shown})"))?,
        );
        let mut blur = node("blur", [("radius", Param::Number(thick * 1.3))], [("source", halo)]);
        blur.timing = clock(n);
        out.insert(soft.clone(), blur);
        out.insert(
            core.clone(),
            path(
                outline(&lines, 0.0),
                color.hex(None),
                format!("min(1, 1.6 * ({shown}))"),
            )?,
        );
        layers.extend([soft, core]);
    }
    let mut all = node("over", [], []);
    for (k, l) in layers.iter().enumerate() {
        all.inputs.insert(format!("in{k}"), l.clone());
    }
    out.insert(id.to_string(), all);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bolt_goes_from_start_to_end_and_is_always_the_same() {
        let of = |seed: u32| {
            let mut lines = Vec::new();
            bolt([500.0, 0.0], [480.0, 700.0], 8.0, 4, &mut Rolls(seed, 0), &mut lines);
            lines
        };
        let a = of(1);
        assert_eq!(a, of(1));
        assert_ne!(a, of(2));
        let main = a.last().unwrap();
        assert_eq!(
            (main.0[0], *main.0.last().unwrap(), main.1),
            ([500.0, 0.0], [480.0, 700.0], 8.0)
        );
        // Four forks, each with two, each with one.
        assert_eq!(a.len(), 1 + 4 * (1 + 2 * (1 + 1)));
        assert!(crate::geom::outline(&outline(&a, 0.0)).unwrap().len() == a.len());
    }
}
